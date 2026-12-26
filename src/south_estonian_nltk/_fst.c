/* The inner loops of _hfst.py in C: lookup, spell checking and suggestions.

   _hfst.py holds the same algorithms in Python and runs them when this module is not built.
   Both must give the same answers in the same order; tests/test_native.py compares them.

   A transducer never changes after it is made, and each call has its own Work, so calls from
   several threads are safe and run without the interpreter lock. */
#include <Python.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TARGETS 0x80000000u /* states from here on point into the transition table */
#define NONE 0xFFFFu
#define BLOCKED (-1)

typedef struct {
    int kind; /* 0 for a symbol that is not a flag diacritic */
    int feature;
    int value; /* 0 when the flag has none, else 2 or more */
} Flag;

typedef struct {
    PyObject_HEAD
    PyObject *owner; /* keeps data alive */
    const unsigned char *data;
    size_t size, index, table;
    int symbols, features;
    char **text;
    int *length;
    Flag *flags;
} Fst;

typedef struct {
    unsigned in, out;
    uint32_t target;
    double weight;
} Arc;

/* A hash map from five numbers to one 8-byte value. */
typedef struct {
    uint32_t key[5];
    uint32_t used;
    union { double weight; int64_t number; } value;
} Entry;

typedef struct {
    Entry *entries;
    size_t size, count;
} Map;

typedef struct {
    double weight;
    int64_t order;
    int at, done;
    uint32_t error, state, flags, text;
} Item;

enum { FINE, NO_MEMORY, DAMAGED, INTERRUPTED };

/* Everything one call allocates, so that one function can free it after any failure. */
typedef struct {
    jmp_buf stop;
    PyThreadState *thread;
    uint32_t steps;
    Map seen, letters, moves, results;
    uint32_t *parent; /* texts are nodes of a tree of bytes: equal texts have equal numbers */
    unsigned char *byte;
    size_t texts, texts_size;
    int *states, *next; /* flag states: one value per feature. 0 unset, 1 empty, negative "not" */
    size_t state_count, state_size;
    int features;
    Item *items;
    size_t item_count, item_size;
    uint32_t *found;
    double *weights;
    size_t found_count, found_size;
} Work;

static void *grow(Work *w, void *old, size_t count, size_t size)
{
    void *new = count > SIZE_MAX / size ? NULL : realloc(old, count * size);
    if (!new)
        longjmp(w->stop, NO_MEMORY);
    return new;
}

static void map_start(Work *w, Map *map)
{
    map->entries = calloc(256, sizeof(Entry));
    if (!map->entries)
        longjmp(w->stop, NO_MEMORY);
    map->size = 256;
    map->count = 0;
}

static Entry *map_slot(Entry *entries, size_t size, const uint32_t *key)
{
    uint64_t hash = 1469598103934665603u;
    size_t i;
    for (i = 0; i < 5; i++) {
        hash = (hash ^ key[i]) * 0x9E3779B97F4A7C15u;
        hash ^= hash >> 29;
    }
    for (i = (size_t)hash & (size - 1);; i = (i + 1) & (size - 1))
        if (!entries[i].used || !memcmp(entries[i].key, key, sizeof entries[i].key))
            return entries + i;
}

/* Return the entry of a key. A new one has used == 1 and the caller sets its value;
   *is_new tells. The pointer is good until the next call on the same map. */
static Entry *map_get(Work *w, Map *map, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, int *is_new)
{
    uint32_t key[5];
    Entry *entry;
    key[0] = a, key[1] = b, key[2] = c, key[3] = d, key[4] = e;
    if (map->count * 2 >= map->size) {
        size_t i, size = map->size * 2;
        Entry *bigger = size > SIZE_MAX / sizeof(Entry) ? NULL : calloc(size, sizeof(Entry));
        if (!bigger)
            longjmp(w->stop, NO_MEMORY);
        for (i = 0; i < map->size; i++)
            if (map->entries[i].used)
                *map_slot(bigger, size, map->entries[i].key) = map->entries[i];
        free(map->entries);
        map->entries = bigger;
        map->size = size;
    }
    entry = map_slot(map->entries, map->size, key);
    *is_new = !entry->used;
    if (*is_new) {
        memcpy(entry->key, key, sizeof key);
        entry->used = 1;
        map->count++;
    }
    return entry;
}

/* Let Ctrl-C through now and then. */
static void tick(Work *w)
{
    int failed;
    if (++w->steps & 0xFFFFF)
        return;
    PyEval_RestoreThread(w->thread);
    failed = PyErr_CheckSignals();
    w->thread = PyEval_SaveThread();
    if (failed)
        longjmp(w->stop, INTERRUPTED);
}

/* --- reading the transducer ----------------------------------------------------------- */

static unsigned u16(const unsigned char *p) { return p[0] | (unsigned)p[1] << 8; }
static uint32_t u32(const unsigned char *p) { return u16(p) | (uint32_t)u16(p + 2) << 16; }

static double f32(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

/* The place of a row, checked against the end of the data. */
static const unsigned char *row_at(Work *w, const Fst *fst, size_t start, uint64_t row, size_t width)
{
    uint64_t at = start + row * width;
    if (at + width > fst->size)
        longjmp(w->stop, DAMAGED);
    return fst->data + at;
}

static int is_flag(const Fst *fst, unsigned symbol)
{
    return symbol < (unsigned)fst->symbols && fst->flags[symbol].kind;
}

static int final_weight(Work *w, const Fst *fst, uint32_t state, double *weight)
{
    const unsigned char *p;
    if (state >= TARGETS) {
        p = row_at(w, fst, fst->table, state - TARGETS, 12);
        *weight = f32(u32(p + 8));
        return u16(p) == NONE && u16(p + 2) == NONE && u32(p + 4) == 1;
    }
    p = row_at(w, fst, fst->index, state, 6);
    *weight = f32(u32(p + 2));
    return u16(p) == NONE && u32(p + 2) != 0xFFFFFFFFu;
}

typedef struct {
    const Fst *fst;
    uint64_t at; /* 0 when there is nothing left */
    unsigned symbol;
} Arcs;

/* Go over the arcs of a state for a symbol. Symbol 0 includes flags. */
static Arcs arcs_of(Work *w, const Fst *fst, uint32_t state, unsigned symbol)
{
    Arcs arcs;
    uint32_t row;
    arcs.fst = fst, arcs.at = 0, arcs.symbol = symbol;
    if (state >= TARGETS) {
        row = state - TARGETS + 1;
    } else {
        const unsigned char *p = row_at(w, fst, fst->index, (uint64_t)state + 1 + symbol, 6);
        if (u16(p) != symbol)
            return arcs;
        if (u32(p + 2) < TARGETS)
            longjmp(w->stop, DAMAGED);
        row = u32(p + 2) - TARGETS;
    }
    arcs.at = fst->table + (uint64_t)row * 12;
    return arcs;
}

static int next_arc(Work *w, Arcs *arcs, Arc *arc)
{
    const Fst *fst = arcs->fst;
    while (arcs->at && arcs->at + 12 <= fst->size) {
        const unsigned char *p = fst->data + arcs->at;
        unsigned in = u16(p);
        int flag = !arcs->symbol && is_flag(fst, in);
        arcs->at += 12;
        if (in == arcs->symbol || flag) {
            arc->in = in, arc->out = u16(p + 2), arc->target = u32(p + 4), arc->weight = f32(u32(p + 8));
            if (arc->out >= (unsigned)fst->symbols)
                longjmp(w->stop, DAMAGED);
            return 1;
        }
        if (in == NONE || in > arcs->symbol)
            break;
    }
    arcs->at = 0;
    return 0;
}

/* --- texts and flag states -------------------------------------------------------------- */

static uint32_t add_text(Work *w, uint32_t text, const char *more, int length)
{
    int i, is_new;
    for (i = 0; i < length; i++) {
        Entry *entry = map_get(w, &w->letters, text, (unsigned char)more[i], 0, 0, 0, &is_new);
        if (is_new) {
            entry->value.number = (int64_t)w->texts;
            if (w->texts == w->texts_size) {
                if (w->texts > UINT32_MAX / 2)
                    longjmp(w->stop, NO_MEMORY);
                w->parent = grow(w, w->parent, w->texts_size * 2, sizeof *w->parent);
                w->byte = grow(w, w->byte, w->texts_size * 2, 1);
                w->texts_size *= 2;
            }
            w->parent[w->texts] = text;
            w->byte[w->texts++] = (unsigned char)more[i];
        }
        text = (uint32_t)entry->value.number;
    }
    return text;
}

/* Apply a flag diacritic. Returns the new flag state, or BLOCKED. */
static int64_t step_flag(Work *w, const Fst *fst, unsigned symbol, uint32_t state)
{
    int is_new;
    Entry *entry = map_get(w, &w->moves, symbol, state, 0, 0, 0, &is_new);
    const Flag *flag = fst->flags + symbol;
    size_t i, width = (size_t)w->features * sizeof(int);
    int now, matches, value = flag->value ? flag->value : 1;
    if (!is_new)
        return entry->value.number;
    memcpy(w->next, w->states + (size_t)state * w->features, width);
    now = w->next[flag->feature];
    matches = flag->value ? now == flag->value : now != 0;
    entry->value.number = state;
    switch (flag->kind) {
    case 'P':
        w->next[flag->feature] = value;
        break;
    case 'N':
        w->next[flag->feature] = -value;
        break;
    case 'C':
        w->next[flag->feature] = 0;
        break;
    case 'R':
        if (!matches)
            entry->value.number = BLOCKED;
        return entry->value.number;
    case 'D':
        if (matches)
            entry->value.number = BLOCKED;
        return entry->value.number;
    case 'U':
        /* A flag without a value agrees with nothing that is set, not even an empty value. */
        if (now && !(flag->value && now == value) && (now > 0 || now == -value))
            return entry->value.number = BLOCKED;
        w->next[flag->feature] = value;
        break;
    default:
        return entry->value.number;
    }
    for (i = 0; i < w->state_count; i++)
        if (!memcmp(w->states + i * w->features, w->next, width))
            return entry->value.number = (int64_t)i;
    if (w->state_count == w->state_size) {
        w->states = grow(w, w->states, w->state_size * 2, width);
        w->state_size *= 2;
    }
    memcpy(w->states + w->state_count * w->features, w->next, width);
    return entry->value.number = (int64_t)w->state_count++;
}

/* --- one call's memory ------------------------------------------------------------------- */

static void work_start(Work *w, const Fst *fst)
{
    map_start(w, &w->seen);
    map_start(w, &w->letters);
    map_start(w, &w->moves);
    map_start(w, &w->results);
    w->features = fst->features ? fst->features : 1;
    w->texts = 1, w->texts_size = 256;
    w->parent = grow(w, NULL, w->texts_size, sizeof *w->parent);
    w->byte = grow(w, NULL, w->texts_size, 1);
    w->state_count = 1, w->state_size = 16;
    w->states = grow(w, NULL, w->state_size * w->features, sizeof(int));
    memset(w->states, 0, w->features * sizeof(int));
    w->next = grow(w, NULL, w->features, sizeof(int));
    w->item_size = 256;
    w->items = grow(w, NULL, w->item_size, sizeof(Item));
    w->found_size = 16;
    w->found = grow(w, NULL, w->found_size, sizeof *w->found);
    w->weights = grow(w, NULL, w->found_size, sizeof *w->weights);
}

static void work_free(Work *w)
{
    free(w->seen.entries), free(w->letters.entries), free(w->moves.entries), free(w->results.entries);
    free(w->parent), free(w->byte), free(w->states), free(w->next);
    free(w->items), free(w->found), free(w->weights);
    free(w);
}

static void push(Work *w, Item item)
{
    if (w->item_count == w->item_size) {
        w->items = grow(w, w->items, w->item_size * 2, sizeof(Item));
        w->item_size *= 2;
    }
    w->items[w->item_count++] = item;
}

/* What was pushed first is read first. */
static void reverse(Item *items, size_t from, size_t to)
{
    while (from + 1 < to) {
        Item item = items[from];
        items[from++] = items[--to];
        items[to] = item;
    }
}

/* Remember an output. Returns its number; a repeated one keeps its place. */
static size_t add_found(Work *w, uint32_t text, double weight, int *is_new)
{
    Entry *entry = map_get(w, &w->results, text, 0, 0, 0, 0, is_new);
    if (*is_new) {
        entry->value.number = (int64_t)w->found_count;
        if (w->found_count == w->found_size) {
            w->found = grow(w, w->found, w->found_size * 2, sizeof *w->found);
            w->weights = grow(w, w->weights, w->found_size * 2, sizeof *w->weights);
            w->found_size *= 2;
        }
        w->found[w->found_count] = text;
        w->weights[w->found_count++] = weight;
    }
    return (size_t)entry->value.number;
}

static Item item_of(double weight, int at, uint32_t state, uint32_t flags, uint32_t text, int done)
{
    Item item;
    memset(&item, 0, sizeof item);
    item.weight = weight, item.at = at, item.state = state, item.flags = flags, item.text = text, item.done = done;
    return item;
}

/* --- the three searches ------------------------------------------------------------------ */

/* In lookup, Item.done counts steps that read nothing, and -1 marks the end of the text. */
static void lookup(Work *w, const Fst *fst, const int *letters, int count)
{
    push(w, item_of(0, 0, 0, 0, 0, 0));
    while (w->item_count) {
        Item x = w->items[--w->item_count];
        Entry *entry;
        Arcs arcs;
        Arc arc;
        size_t from;
        int is_new;
        tick(w);
        if (x.done < 0) {
            size_t i = add_found(w, x.text, x.weight, &is_new);
            if (x.weight < w->weights[i])
                w->weights[i] = x.weight;
            continue;
        }
        entry = map_get(w, &w->seen, (uint32_t)x.at, x.state, x.flags, x.text, 0, &is_new);
        if (!is_new && entry->value.weight <= x.weight)
            continue;
        entry->value.weight = x.weight;
        from = w->item_count;
        if (x.at == count) {
            double end;
            if (final_weight(w, fst, x.state, &end) && x.weight + end < HUGE_VAL)
                push(w, item_of(x.weight + end, x.at, x.state, x.flags, x.text, -1));
        } else {
            arcs = arcs_of(w, fst, x.state, (unsigned)letters[x.at]);
            while (next_arc(w, &arcs, &arc))
                push(w, item_of(x.weight + arc.weight, x.at + 1, arc.target, x.flags,
                                add_text(w, x.text, fst->text[arc.out], fst->length[arc.out]), 0));
            reverse(w->items, from, w->item_count);
        }
        if (x.done < 500) { /* a loop that reads nothing would never end */
            from = w->item_count;
            arcs = arcs_of(w, fst, x.state, 0);
            while (next_arc(w, &arcs, &arc)) {
                int64_t flags = arc.in ? step_flag(w, fst, arc.in, x.flags) : x.flags;
                if (flags != BLOCKED)
                    push(w, item_of(x.weight + arc.weight, x.at, arc.target, (uint32_t)flags,
                                    is_flag(fst, arc.out) ? x.text
                                        : add_text(w, x.text, fst->text[arc.out], fst->length[arc.out]),
                                    x.done + 1));
            }
            reverse(w->items, from, w->item_count);
        }
    }
}

typedef struct {
    int *numbers;
    int count;
} Numbers;

/* Letters the lexicon does not know (-1) follow its wildcards. */
static int is_correct(Work *w, const Fst *lexicon, const Numbers *letters, const Numbers *wild)
{
    push(w, item_of(0, 0, 0, 0, 0, 0));
    while (w->item_count) {
        Item x = w->items[--w->item_count];
        Arcs arcs;
        Arc arc;
        int is_new;
        tick(w);
        map_get(w, &w->seen, (uint32_t)x.at, x.state, x.flags, 0, 0, &is_new);
        if (!is_new)
            continue;
        if (x.at == letters->count) {
            double end;
            if (final_weight(w, lexicon, x.state, &end))
                return 1;
        } else {
            int letter = letters->numbers[x.at], i, ways = letter >= 0 ? 1 : wild->count;
            for (i = 0; i < ways; i++) {
                arcs = arcs_of(w, lexicon, x.state, (unsigned)(letter >= 0 ? letter : wild->numbers[i]));
                while (next_arc(w, &arcs, &arc))
                    push(w, item_of(0, x.at + 1, arc.target, x.flags, 0, 0));
            }
        }
        arcs = arcs_of(w, lexicon, x.state, 0);
        while (next_arc(w, &arcs, &arc)) {
            int64_t flags = arc.in ? step_flag(w, lexicon, arc.in, x.flags) : x.flags;
            if (flags != BLOCKED)
                push(w, item_of(0, x.at, arc.target, (uint32_t)flags, 0, 0));
        }
    }
    return 0;
}

static int before(const Item *a, const Item *b)
{
    return a->weight < b->weight || (a->weight == b->weight && a->order < b->order);
}

static void heap_push(Work *w, Item item, uint32_t error, int64_t *order)
{
    size_t i = w->item_count;
    item.error = error;
    item.order = (*order)++;
    push(w, item);
    while (i && before(&item, w->items + (i - 1) / 2)) {
        w->items[i] = w->items[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    w->items[i] = item;
}

static Item heap_pop(Work *w)
{
    Item *items = w->items, first = items[0], last = items[--w->item_count];
    size_t i = 0, child;
    while ((child = 2 * i + 1) < w->item_count) {
        if (child + 1 < w->item_count && before(items + child + 1, items + child))
            child++;
        if (!before(items + child, &last))
            break;
        items[i] = items[child];
        i = child;
    }
    items[i] = last;
    return first;
}

typedef struct {
    Numbers in_errors, in_lexicon; /* the letters of the word */
    Numbers to_lexicon;            /* symbols of the error model as symbols of the lexicon */
    Numbers errors_wild, lexicon_wild;
    char **letters; /* the letters of the word in UTF-8 */
    int *lengths;
} Query;

static void suggest(Work *w, const Fst *errors, const Fst *lexicon, const Query *q, long long limit, long long max_steps)
{
    int64_t order = 0;
    double worst = 0;
    long long step;
    int count = q->in_errors.count, is_new;
    heap_push(w, item_of(0, 0, 0, 0, 0, 0), 0, &order);
    for (step = 0; step < max_steps && w->item_count; step++) {
        Item x = heap_pop(w);
        Arcs arcs, moves;
        Arc arc, move;
        double end, other_end;
        int way, ways;
        tick(w);
        if ((long long)w->found_count >= limit && x.weight > worst + 1e-4)
            break;
        if (x.done) {
            add_found(w, x.text, x.weight, &is_new);
            worst = x.weight;
            continue;
        }
        map_get(w, &w->seen, (uint32_t)x.at, x.error, x.state, x.flags, x.text, &is_new);
        if (!is_new)
            continue;
        if (x.at == count && final_weight(w, errors, x.error, &end) && final_weight(w, lexicon, x.state, &other_end))
            heap_push(w, item_of(x.weight + (end + other_end), x.at, x.state, x.flags, x.text, 1), x.error, &order);
        arcs = arcs_of(w, lexicon, x.state, 0);
        while (next_arc(w, &arcs, &arc)) {
            int64_t flags = arc.in ? step_flag(w, lexicon, arc.in, x.flags) : x.flags;
            if (flags != BLOCKED)
                heap_push(w, item_of(x.weight + arc.weight, x.at, arc.target, (uint32_t)flags, x.text, 0), x.error, &order);
        }
        /* First the moves of the error model that read nothing, then those that read the next letter. */
        ways = x.at == count ? 0 : q->in_errors.numbers[x.at] >= 0 ? 1 : q->errors_wild.count;
        for (way = -1; way < ways; way++) {
            int after = way < 0 ? x.at : x.at + 1;
            int read = way < 0 ? 0 : q->in_errors.numbers[x.at] >= 0 ? q->in_errors.numbers[x.at] : q->errors_wild.numbers[way];
            moves = arcs_of(w, errors, x.error, (unsigned)read);
            while (next_arc(w, &moves, &move)) {
                int kept = 0, i, symbol, tries;
                if (!move.out) {
                    heap_push(w, item_of(x.weight + move.weight, after, x.state, x.flags, x.text, 0), move.target, &order);
                    continue;
                }
                for (i = 0; i < q->errors_wild.count; i++)
                    kept |= move.out == (unsigned)q->errors_wild.numbers[i];
                if (kept && after == x.at)
                    continue;
                symbol = kept ? q->in_lexicon.numbers[x.at] : q->to_lexicon.numbers[move.out];
                tries = symbol >= 0 ? 1 : q->lexicon_wild.count;
                for (i = 0; i < tries; i++) {
                    arcs = arcs_of(w, lexicon, x.state, (unsigned)(symbol >= 0 ? symbol : q->lexicon_wild.numbers[i]));
                    while (next_arc(w, &arcs, &arc)) {
                        uint32_t text = kept ? add_text(w, x.text, q->letters[x.at], q->lengths[x.at])
                                             : add_text(w, x.text, errors->text[move.out], errors->length[move.out]);
                        heap_push(w, item_of(x.weight + move.weight + arc.weight, after, arc.target, x.flags, text, 0),
                                  move.target, &order);
                    }
                }
            }
        }
    }
}

/* --- the Python side ---------------------------------------------------------------------- */

/* Read a list of numbers, each from low up to (not including) high. */
static int read_numbers(PyObject *list, Numbers *out, long low, long high)
{
    Py_ssize_t i, count;
    if (!PyList_Check(list)) {
        PyErr_SetString(PyExc_TypeError, "expected a list of numbers");
        return 0;
    }
    count = PyList_Size(list);
    if (count >= INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "the list is too long");
        return 0;
    }
    out->numbers = malloc((count ? (size_t)count : 1) * sizeof(int));
    if (!out->numbers) {
        PyErr_NoMemory();
        return 0;
    }
    out->count = (int)count;
    for (i = 0; i < count; i++) {
        long number = PyLong_AsLong(PyList_GetItem(list, i));
        if (number == -1 && PyErr_Occurred())
            return 0;
        if (number < low || number >= high) {
            PyErr_SetString(PyExc_ValueError, "a symbol number is out of range");
            return 0;
        }
        out->numbers[i] = (int)number;
    }
    return 1;
}

/* Copy a list of bytes objects. */
static int read_texts(PyObject *list, Py_ssize_t count, char ***texts, int **lengths)
{
    Py_ssize_t i;
    if (!PyList_Check(list) || PyList_Size(list) != count) {
        PyErr_SetString(PyExc_TypeError, "expected a list of bytes of the right length");
        return 0;
    }
    *texts = calloc(count ? (size_t)count : 1, sizeof **texts);
    *lengths = calloc(count ? (size_t)count : 1, sizeof **lengths);
    if (!*texts || !*lengths) {
        PyErr_NoMemory();
        return 0;
    }
    for (i = 0; i < count; i++) {
        char *text;
        Py_ssize_t length;
        if (PyBytes_AsStringAndSize(PyList_GetItem(list, i), &text, &length) < 0)
            return 0;
        if (length > 0xFFFF) {
            PyErr_SetString(PyExc_ValueError, "a symbol is too long");
            return 0;
        }
        (*texts)[i] = malloc((size_t)length + 1);
        if (!(*texts)[i]) {
            PyErr_NoMemory();
            return 0;
        }
        memcpy((*texts)[i], text, (size_t)length + 1);
        (*lengths)[i] = (int)length;
    }
    return 1;
}

static void free_texts(char **texts, int *lengths, Py_ssize_t count)
{
    Py_ssize_t i;
    for (i = 0; texts && i < count; i++)
        free(texts[i]);
    free(texts);
    free(lengths);
}

static PyObject *failure(int code)
{
    if (code == NO_MEMORY)
        return PyErr_NoMemory();
    if (code == DAMAGED)
        PyErr_SetString(PyExc_ValueError, "The HFST file is damaged.");
    return NULL; /* INTERRUPTED: the signal handler has set the exception */
}

/* Return [(text, weight), ...] in the order they were found. */
static PyObject *results(Work *w)
{
    PyObject *list = PyList_New(0);
    char *buffer = NULL;
    size_t i, size = 0;
    for (i = 0; list && i < w->found_count; i++) {
        size_t length = 0, at;
        uint32_t node;
        PyObject *text, *pair = NULL;
        for (node = w->found[i]; node; node = w->parent[node])
            length++;
        if (length + 1 > size) {
            char *bigger = realloc(buffer, length + 1);
            if (!bigger) {
                PyErr_NoMemory();
                Py_CLEAR(list);
                break;
            }
            buffer = bigger;
            size = length + 1;
        }
        for (node = w->found[i], at = length; node; node = w->parent[node])
            buffer[--at] = (char)w->byte[node];
        text = PyUnicode_DecodeUTF8(buffer, (Py_ssize_t)length, "surrogatepass");
        if (text)
            pair = Py_BuildValue("(Nd)", text, w->weights[i]);
        if (!pair || PyList_Append(list, pair) < 0)
            Py_CLEAR(list);
        Py_XDECREF(pair);
    }
    free(buffer);
    return list;
}

static PyObject *fst_lookup(PyObject *self, PyObject *list)
{
    const Fst *fst = (Fst *)self;
    Numbers letters = {NULL, 0};
    PyObject *found = NULL;
    Work *w = calloc(1, sizeof *w);
    int code;
    if (!w)
        return PyErr_NoMemory();
    if (read_numbers(list, &letters, 0, fst->symbols)) {
        w->thread = PyEval_SaveThread();
        code = setjmp(w->stop);
        if (!code) {
            work_start(w, fst);
            lookup(w, fst, letters.numbers, letters.count);
        }
        PyEval_RestoreThread(w->thread);
        found = code ? failure(code) : results(w);
    }
    free(letters.numbers);
    work_free(w);
    return found;
}

static PyObject *fst_is_correct(PyObject *self, PyObject *args)
{
    const Fst *fst = (Fst *)self;
    PyObject *letter_list, *wild_list, *answer = NULL;
    Numbers letters = {NULL, 0}, wild = {NULL, 0};
    volatile int correct = 0;
    int code;
    Work *w;
    if (!PyArg_ParseTuple(args, "OO", &letter_list, &wild_list))
        return NULL;
    w = calloc(1, sizeof *w);
    if (!w)
        return PyErr_NoMemory();
    if (read_numbers(letter_list, &letters, -1, fst->symbols) && read_numbers(wild_list, &wild, 0, fst->symbols)) {
        w->thread = PyEval_SaveThread();
        code = setjmp(w->stop);
        if (!code) {
            work_start(w, fst);
            correct = is_correct(w, fst, &letters, &wild);
        }
        PyEval_RestoreThread(w->thread);
        answer = code ? failure(code) : PyBool_FromLong(correct);
    }
    free(letters.numbers);
    free(wild.numbers);
    work_free(w);
    return answer;
}

static PyObject *fst_suggest(PyObject *self, PyObject *args)
{
    const Fst *errors = (Fst *)self, *lexicon;
    PyObject *other, *word, *in_errors, *in_lexicon, *to_lexicon, *errors_wild, *lexicon_wild, *found = NULL;
    long long limit, max_steps;
    Query q;
    Work *w;
    int code;
    if (!PyArg_ParseTuple(args, "OOOOOOOLL", &other, &word, &in_errors, &in_lexicon, &to_lexicon, &errors_wild,
                          &lexicon_wild, &limit, &max_steps))
        return NULL;
    if (Py_TYPE(other) != Py_TYPE(self)) {
        PyErr_SetString(PyExc_TypeError, "the lexicon must be a transducer");
        return NULL;
    }
    lexicon = (Fst *)other;
    memset(&q, 0, sizeof q);
    w = calloc(1, sizeof *w);
    if (!w)
        return PyErr_NoMemory();
    if (read_numbers(in_errors, &q.in_errors, -1, errors->symbols)
        && read_numbers(in_lexicon, &q.in_lexicon, -1, lexicon->symbols)
        && read_numbers(to_lexicon, &q.to_lexicon, -1, lexicon->symbols)
        && read_numbers(errors_wild, &q.errors_wild, 0, errors->symbols)
        && read_numbers(lexicon_wild, &q.lexicon_wild, 0, lexicon->symbols)
        && read_texts(word, q.in_errors.count, &q.letters, &q.lengths)) {
        if (q.in_lexicon.count != q.in_errors.count || q.to_lexicon.count != errors->symbols) {
            PyErr_SetString(PyExc_ValueError, "the lists do not fit together");
        } else {
            w->thread = PyEval_SaveThread();
            code = setjmp(w->stop);
            if (!code) {
                work_start(w, lexicon);
                suggest(w, errors, lexicon, &q, limit, max_steps);
            }
            PyEval_RestoreThread(w->thread);
            found = code ? failure(code) : results(w);
        }
    }
    free_texts(q.letters, q.lengths, q.in_errors.count);
    free(q.in_errors.numbers), free(q.in_lexicon.numbers), free(q.to_lexicon.numbers);
    free(q.errors_wild.numbers), free(q.lexicon_wild.numbers);
    work_free(w);
    return found;
}

static void fst_dealloc(PyObject *self)
{
    Fst *fst = (Fst *)self;
    PyTypeObject *type = Py_TYPE(self);
    freefunc release = (freefunc)PyType_GetSlot(type, Py_tp_free);
    free_texts(fst->text, fst->length, fst->symbols);
    free(fst->flags);
    Py_XDECREF(fst->owner);
    release(self);
    Py_DECREF(type);
}

/* Fst(data, index, table, symbols, flags): flags has (kind, feature, value) for each symbol. */
static PyObject *fst_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    PyObject *owner, *symbols, *flags;
    Py_ssize_t index, table, size, count, i;
    char *data;
    Fst *fst;
    (void)kwargs;
    if (!PyArg_ParseTuple(args, "SnnOO", &owner, &index, &table, &symbols, &flags))
        return NULL;
    if (PyBytes_AsStringAndSize(owner, &data, &size) < 0)
        return NULL;
    if (!PyList_Check(symbols) || !PyList_Check(flags) || PyList_Size(symbols) != PyList_Size(flags)) {
        PyErr_SetString(PyExc_TypeError, "expected two lists of the same length");
        return NULL;
    }
    count = PyList_Size(symbols);
    if (index < 0 || table < index || table > size || count < 1 || count > 0xFFFF) {
        PyErr_SetString(PyExc_ValueError, "The HFST file is damaged.");
        return NULL;
    }
    fst = (Fst *)((allocfunc)PyType_GetSlot(type, Py_tp_alloc))(type, 0);
    if (!fst)
        return NULL;
    fst->owner = Py_NewRef(owner);
    fst->data = (const unsigned char *)data;
    fst->size = (size_t)size, fst->index = (size_t)index, fst->table = (size_t)table;
    fst->symbols = (int)count;
    fst->flags = calloc((size_t)count, sizeof(Flag));
    if (!fst->flags) {
        PyErr_NoMemory();
        goto failed;
    }
    if (!read_texts(symbols, count, &fst->text, &fst->length))
        goto failed;
    for (i = 0; i < count; i++) {
        Flag *flag = fst->flags + i;
        if (!PyArg_ParseTuple(PyList_GetItem(flags, i), "iii", &flag->kind, &flag->feature, &flag->value))
            goto failed;
        if (flag->feature < 0 || flag->feature >= 0xFFFF || flag->value < 0) {
            PyErr_SetString(PyExc_ValueError, "a flag is out of range");
            goto failed;
        }
        if (flag->kind && flag->feature >= fst->features)
            fst->features = flag->feature + 1;
    }
    return (PyObject *)fst;
failed:
    Py_DECREF(fst);
    return NULL;
}

static PyMethodDef fst_methods[] = {
    {"lookup", fst_lookup, METH_O, "Every output for a list of symbols, with its lowest weight."},
    {"is_correct", fst_is_correct, METH_VARARGS, "Whether this lexicon accepts the letters."},
    {"suggest", fst_suggest, METH_VARARGS, "The closest words of a lexicon, by this error model."},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot fst_slots[] = {
    {Py_tp_new, (void *)fst_new},
    {Py_tp_dealloc, (void *)fst_dealloc},
    {Py_tp_methods, fst_methods},
    {Py_tp_doc, (void *)"A weighted transducer in HFST's optimized-lookup format."},
    {0, NULL},
};

static PyType_Spec fst_spec = {"south_estonian_nltk._fst.Fst", sizeof(Fst), 0, Py_TPFLAGS_DEFAULT, fst_slots};

static int module_exec(PyObject *module)
{
    PyObject *type = PyType_FromSpec(&fst_spec);
    int failed = !type || PyModule_AddObjectRef(module, "Fst", type) < 0;
    Py_XDECREF(type);
    return failed ? -1 : 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, (void *)module_exec},
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fst", NULL, 0, NULL, module_slots, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__fst(void) { return PyModuleDef_Init(&module); }
