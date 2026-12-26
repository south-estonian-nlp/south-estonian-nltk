from __future__ import annotations

import gzip
import hashlib
import lzma
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .giella import ResourceUnavailable

DEFAULT_DATA_REPO = "south-estonian-nlp/south-estonian-corpora"
DEFAULT_ANNOTATIONS_REPO = "south-estonian-nlp/south-estonian-annotations-silver"
DEFAULT_WORDNET_REPO = "south-estonian-nlp/south-estonian-wordnet"
DEFAULT_GIELLA_REPO = "south-estonian-nlp/south-estonian-giellalt"
DEFAULT_LID_REPO = "south-estonian-nlp/south-estonian-langid"
DEFAULT_NEURAL_REPO = "south-estonian-nlp/south-estonian-estroberta"
DEFAULT_EMBEDDINGS_REPO = "south-estonian-nlp/south-estonian-embeddings"
DEFAULT_TRANSLATION_REPO = "south-estonian-nlp/suur-vanker"
DEFAULT_SMALL_TRANSLATION_REPO = "south-estonian-nlp/vaike-vanker"

# What to tell people when they download a dataset, and its licence files.
DATASET_TERMS: dict[str, tuple[str, tuple[str, ...]]] = {
    DEFAULT_DATA_REPO: (
        "South Estonian Corpora: noncommercial use only (CC BY-NC-SA 4.0 and other source licences).",
        ("NOTICE", "LICENSE-NC-SA")),
    DEFAULT_ANNOTATIONS_REPO: (
        "South Estonian annotations: CC BY-SA 4.0. SMUGRI-4 rows are noncommercial only (CC BY-NC-SA 4.0).",
        ("NOTICE", "LICENSE-NC-SA")),
    DEFAULT_WORDNET_REPO: (
        "LE-WordNet: CC BY 4.0 for its own content. Source dictionaries keep their own terms.",
        ("NOTICE.md",)),
}
_terms_shown: set[str] = set()
# Said instead of a bare 404 when a variety has no pack of its own.
PUBLISHED = {
    "corpora": "Text corpora are published for vro, seto and mulgi.",
    "words": "Word lists are published for vro, seto, mulgi and tartu.",
    "parallel": "Parallel texts are published for vro, seto and mulgi.",
    "parallel-quality": "Translation scores are published for vro, seto and mulgi.",
}


class NotPublished(ResourceUnavailable):
    """The dataset has no such file, as opposed to a failed download."""


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    name: str
    repo_type: str  # "dataset" or "model"
    hf_path: str
    is_dir: bool = False
    description: str = ""
    tier: str = "core"  # "core", "extended", or "model"
    public_repo_env: str | None = None
    public_repo_default: str | None = None

    @property
    def default_repo(self) -> str:
        if self.public_repo_default is not None:
            env_name = self.public_repo_env or "SE_HF_DATA_REPO"
            return os.environ.get(env_name, self.public_repo_default)
        return os.environ.get("SE_HF_DATA_REPO", DEFAULT_DATA_REPO)

    def subpath(self, filename: str | None = None) -> str:
        """Path of this resource, or of one file in it, inside its repo."""
        return "/".join(part for part in (self.hf_path, (filename or "").lstrip("/")) if part)


RESOURCES: dict[str, ResourceSpec] = {
    "meta": ResourceSpec(
        name="meta",
        repo_type="dataset",
        hf_path="meta",
        is_dir=True,
        description="Corpus source registry (licenses, kinds) and document metadata (dates, localities, char_count)",
        tier="core",
    ),
    "corpora": ResourceSpec(
        name="corpora",
        repo_type="dataset",
        hf_path="corpora",
        is_dir=True,
        description="Split South Estonian corpora by level (documents, paragraphs, sentences, utterances)",
        tier="core",
    ),
    "words": ResourceSpec(
        name="words",
        repo_type="dataset",
        hf_path="corpora/words",
        is_dir=True,
        description="Precomputed South Estonian bag-of-words / frequency wordlists per variety",
        tier="core",
    ),
    "dictionary": ResourceSpec(
        name="dictionary",
        repo_type="dataset",
        hf_path="dictionary/dictionary.sqlite.gz",
        is_dir=False,
        description="Combined 7-variety South Estonian read-only SQLite dictionary (FTS5, no vectors)",
        tier="core",
    ),
    "wordnet": ResourceSpec(
        name="wordnet",
        repo_type="dataset",
        hf_path="lewn-public.xml.xz",
        is_dir=False,
        description="South Estonian WordNet (LE-WordNet WN-LMF XML across 7 varieties)",
        tier="core",
        public_repo_env="SE_HF_WORDNET_REPO",
        public_repo_default=DEFAULT_WORDNET_REPO,
    ),
    "ud": ResourceSpec(
        name="ud",
        repo_type="dataset",
        hf_path="ud",
        is_dir=True,
        description="Same files as ud-silver (gated dataset)",
        tier="extended",
        public_repo_env="SE_HF_ANNOTATIONS_REPO",
        public_repo_default=DEFAULT_ANNOTATIONS_REPO,
    ),
    "parallel": ResourceSpec(
        name="parallel",
        repo_type="dataset",
        hf_path="parallel",
        is_dir=True,
        description="South Estonian parallel corpora (human + LLM pairs, plus engines.json)",
        tier="core",
    ),
    "parallel-mt": ResourceSpec(
        name="parallel-mt",
        repo_type="dataset",
        hf_path="parallel-mt",
        is_dir=True,
        description="Silver machine-translated (MT) South Estonian parallel corpora",
        tier="extended",
    ),
    "parallel-quality": ResourceSpec(
        name="parallel-quality",
        repo_type="dataset",
        hf_path="parallel-quality",
        is_dir=True,
        description="Fine-grained translation quality rubric scores (4-decimal probabilities) keyed by unit_id and engine",
        tier="extended",
    ),
    "annotations": ResourceSpec(
        name="annotations",
        repo_type="dataset",
        hf_path="annotations",
        is_dir=True,
        description="Silver multi-task NLP annotations (18 tasks across South Estonian varieties; gated public dataset)",
        tier="extended",
        public_repo_env="SE_HF_ANNOTATIONS_REPO",
        public_repo_default=DEFAULT_ANNOTATIONS_REPO,
    ),
    "ud-silver": ResourceSpec(
        name="ud-silver",
        repo_type="dataset",
        hf_path="ud",
        is_dir=True,
        description="Silver Universal Dependencies CoNLL-U treebanks across South Estonian varieties (gated public dataset)",
        tier="extended",
        public_repo_env="SE_HF_ANNOTATIONS_REPO",
        public_repo_default=DEFAULT_ANNOTATIONS_REPO,
    ),
    "giella": ResourceSpec(
        name="giella",
        repo_type="model",
        hf_path="giella",
        is_dir=True,
        description="Experimental GiellaLT HFST morphological analyzers, generators, hyphenators, .zhfst spellers, and native .zcheck grammar checkers (Võro, Seto, Mulgi)",
        tier="model",
        public_repo_env="SE_HF_GIELLA_REPO",
        public_repo_default=DEFAULT_GIELLA_REPO,
    ),
    "lid": ResourceSpec(
        name="lid",
        repo_type="model",
        hf_path="",
        is_dir=True,
        description="Language identification for Estonian, the South Estonian varieties and 14 other languages",
        tier="model",
        public_repo_env="SE_HF_LID_REPO",
        public_repo_default=DEFAULT_LID_REPO,
    ),
    "neural": ResourceSpec(
        name="neural",
        repo_type="model",
        hf_path="",
        is_dir=True,
        description="EstRoBERTa model for tags, lemmas, syntax, names, word senses and spelling (Võro, Seto, Mulgi)",
        tier="model",
        public_repo_env="SE_HF_NEURAL_REPO",
        public_repo_default=DEFAULT_NEURAL_REPO,
    ),
    "embeddings": ResourceSpec(
        name="embeddings",
        repo_type="model",
        hf_path="",
        is_dir=True,
        description="Sentence embeddings for search and comparison (Võro, Seto, Mulgi, Estonian, English)",
        tier="model",
        public_repo_env="SE_HF_EMBEDDINGS_REPO",
        public_repo_default=DEFAULT_EMBEDDINGS_REPO,
    ),
    "translation": ResourceSpec(
        name="translation",
        repo_type="model",
        hf_path="",
        is_dir=True,
        description="Translation between South Estonian varieties, Estonian and English (noncommercial)",
        tier="model",
        public_repo_env="SE_HF_TRANSLATION_REPO",
        public_repo_default=DEFAULT_TRANSLATION_REPO,
    ),
    "translation-small": ResourceSpec(
        name="translation-small",
        repo_type="model",
        hf_path="",
        is_dir=True,
        description="Smaller, faster translation between South Estonian varieties, Estonian and English (noncommercial)",
        tier="model",
        public_repo_env="SE_HF_SMALL_TRANSLATION_REPO",
        public_repo_default=DEFAULT_SMALL_TRANSLATION_REPO,
    ),
}

CORE_RESOURCES: tuple[str, ...] = tuple(
    name for name, spec in RESOURCES.items() if spec.tier == "core"
)


def list_resources() -> dict[str, ResourceSpec]:
    """Return the registered downloadable corpora and model resources."""
    return dict(RESOURCES)


def cache_dir() -> Path:
    """Return the local cache root for downloaded South Estonian resources."""
    base = os.environ.get("SE_DATA_DIR")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".cache" / "south_estonian"


def unpacked_name(path: Path) -> Path:
    """Where the unpacked copy of a compressed file goes. It changes when the file does."""
    info = path.stat()
    key = hashlib.sha256(f"{path.resolve()}|{info.st_size}|{info.st_mtime_ns}".encode()).hexdigest()[:16]
    return cache_dir() / "unpacked" / f"{key}-{path.stem}"


def unpacked(path: Path) -> Path:
    """Return `path`, or a cached unpacked copy when it is compressed."""
    openers = {".gz": gzip.open, ".xz": lzma.open}
    if path.suffix not in openers:
        return path
    dest = unpacked_name(path)
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with openers[path.suffix](path, "rb") as raw, tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            shutil.copyfileobj(raw, tmp, 1 << 20)
        os.replace(tmp.name, dest)
    return dest


def hf_token(token: str | None = None) -> str | None:
    """Resolve a Hugging Face token from argument, env vars, or the local HF CLI cache."""
    if token:
        return token.strip()
    for env_key in ("SE_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_key)
        if value and value.strip():
            return value.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        value = token_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def _local_data_candidate(spec: ResourceSpec, filename: str | None = None) -> Path | None:
    base = os.environ.get("SE_DATA_DIR")
    if not base:
        return None
    subpath = spec.subpath(filename)
    if not subpath:
        return None
    candidate = Path(base).expanduser() / subpath
    if candidate.exists():
        return candidate
    return None


class _DropTokenOffHost(HTTPRedirectHandler):
    """urllib copies every header to a redirect target; keep the token on its own host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_url, new_url = urlsplit(req.full_url), urlsplit(new.full_url)
            if (old_url.scheme, old_url.netloc) != (new_url.scheme, new_url.netloc):
                new.remove_header("Authorization")
        return new


def _open(url: str, *, token: str | None, timeout: float):
    """Open anonymously; send the token only if the server asks for it."""
    opener = build_opener(_DropTokenOffHost)
    headers = {"User-Agent": "south-estonian-nltk"}
    try:
        return opener.open(Request(url, headers=headers), timeout=timeout)
    except HTTPError as exc:
        if exc.code not in (401, 403) or not token:
            raise
    return opener.open(Request(url, headers={**headers, "Authorization": f"Bearer {token}"}), timeout=timeout)


def _stdlib_download_file(repo_id: str, repo_type: str, filename: str, dest: Path, *,
                          token: str | None = None, revision: str = "main",
                          timeout: float = 60.0) -> Path:
    prefix = "datasets/" if repo_type == "dataset" else ""
    encoded_repo = "/".join(quote(part, safe="") for part in repo_id.split("/"))
    encoded_file = "/".join(quote(part, safe="") for part in filename.split("/"))
    url = f"https://huggingface.co/{prefix}{encoded_repo}/resolve/{quote(revision, safe='')}/{encoded_file}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _open(url, token=hf_token(token), timeout=timeout) as response, \
                tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            shutil.copyfileobj(response, tmp)
            tmp_path = Path(tmp.name)
        tmp_path.replace(dest)
        return dest
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise ResourceUnavailable(
                f"Authentication required for gated Hugging Face {repo_type} repo '{repo_id}'. "
                f"If gated, accept the repository terms on https://huggingface.co/datasets/{repo_id}, "
                "and set HF_TOKEN, pass token='hf_...', or run `hf auth login`."
            ) from exc
        if exc.code == 404:
            raise ResourceUnavailable(
                f"Resource '{filename}' was not found in Hugging Face {repo_type} repo '{repo_id}'."
            ) from exc
        raise ResourceUnavailable(
            f"Hugging Face download failed for '{repo_id}/{filename}' (HTTP {exc.code})."
        ) from exc
    except (OSError, URLError) as exc:
        raise ResourceUnavailable(
            f"Could not download '{filename}' from Hugging Face repo '{repo_id}': {exc}"
        ) from exc


def _show_terms(repo_id: str, *, token: str | None, revision: str) -> None:
    """Fetch a dataset's licence files and say once, on stderr, what its terms are."""
    if repo_id not in DATASET_TERMS or repo_id in _terms_shown:
        return
    _terms_shown.add(repo_id)
    summary, files = DATASET_TERMS[repo_id]
    details = f"https://huggingface.co/datasets/{repo_id}"
    try:
        try:
            import huggingface_hub
        except ImportError:
            root = cache_dir() / "dataset" / repo_id.replace("/", "--")
            paths = [root / name if (root / name).is_file() else
                     _stdlib_download_file(repo_id, "dataset", name, root / name, token=token, revision=revision)
                     for name in files]
        else:
            paths = [huggingface_hub.hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=name,
                                                     revision=revision, token=token) for name in files]
        details = str(paths[0])
    except Exception:  # noqa: BLE001, S110 - the data is already here; the web page has the same terms
        pass
    print(f"{summary} Details: {details}", file=sys.stderr)


def download(resource: str, *, filename: str | None = None, token: str | None = None,
             repo_id: str | None = None,
             revision: str = "main", force: bool = False) -> Path | dict[str, Path]:
    """Download a registered corpus or model resource from Hugging Face Hub.

    Pass ``resource="core"`` to download all core dataset packs. The first download from
    each dataset also fetches its licence files and prints a one-line summary to stderr.
    Uses ``huggingface_hub`` when installed (supporting gated repos, snapshots, and Xet/LFS),
    and falls back to stdlib HTTPS with Bearer token authentication for single files.
    """
    try:
        path = _download(resource, filename=filename, token=token, repo_id=repo_id,
                         revision=revision, force=force)
    except ResourceUnavailable as exc:
        missing = "404" in str(exc) or "not found" in str(exc)
        if missing and filename and resource in PUBLISHED:
            raise NotPublished(f"{PUBLISHED[resource]} ({filename} does not exist.)") from exc
        raise
    if resource != "core":  # each part of "core" comes through here itself
        _show_terms(repo_id or RESOURCES[resource].default_repo, token=hf_token(token), revision=revision)
    return path


def _download(resource: str, *, filename: str | None = None, token: str | None = None,
             repo_id: str | None = None,
             revision: str = "main", force: bool = False) -> Path | dict[str, Path]:
    if resource == "core":
        if filename is not None:
            raise ValueError("Cannot pass filename when downloading the 'core' meta-pack.")
        return {
            name: download(name, token=token, repo_id=repo_id, revision=revision, force=force)
            for name in CORE_RESOURCES
        }
    if resource not in RESOURCES:
        available = ", ".join(["core", *sorted(RESOURCES)])
        raise ValueError(f"Unknown resource {resource!r}. Choose from: {available}.")
    spec = RESOURCES[resource]
    target_repo = repo_id or spec.default_repo
    resolved_token = hf_token(token)
    subpath = spec.subpath(filename)
    downloading_dir = spec.is_dir and filename is None

    try:
        import huggingface_hub
    except ImportError:
        huggingface_hub = None

    if huggingface_hub is not None:
        try:
            if downloading_dir:
                local = huggingface_hub.snapshot_download(
                    repo_id=target_repo,
                    repo_type=spec.repo_type,
                    revision=revision,
                    allow_patterns=[f"{subpath}/**", subpath] if subpath else None,
                    token=resolved_token,
                    force_download=force,
                )
                return Path(local) / subpath
            local = huggingface_hub.hf_hub_download(
                repo_id=target_repo,
                repo_type=spec.repo_type,
                filename=subpath,
                revision=revision,
                token=resolved_token,
                force_download=force,
            )
            return Path(local)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (401, 403):
                raise ResourceUnavailable(
                    f"Authentication required for gated Hugging Face {spec.repo_type} repo '{target_repo}'. "
                    f"If gated, accept the repository terms on https://huggingface.co/datasets/{target_repo}, "
                    "and set HF_TOKEN, pass token='hf_...', or run `hf auth login`."
                ) from exc
            raise ResourceUnavailable(
                f"Failed to download '{resource}' from Hugging Face repo '{target_repo}': {exc}"
            ) from exc

    if downloading_dir:
        raise ResourceUnavailable(
            f"Downloading directory resource '{resource}' requires huggingface_hub. "
            "Install it with `pip install south-estonian-nltk[hub]` or pass a specific filename."
        )

    dest = cache_dir() / spec.repo_type / target_repo.replace("/", "--") / subpath
    if dest.is_file() and not force:
        return dest
    return _stdlib_download_file(target_repo, spec.repo_type, subpath, dest,
                                 token=resolved_token, revision=revision)


def _path_has_content(path: Path) -> bool:
    if path.is_file():
        return True
    if path.is_dir():
        for root, _, files in os.walk(path):
            if files:
                return True
    return False


def resolve_resource(resource: str, *, path: str | Path | None = None,
                     filename: str | None = None,
                     token: str | None = None, repo_id: str | None = None,
                     auto_download: bool = False) -> Path:
    """Resolve a resource from explicit path -> SE_DATA_DIR -> local cache -> optional HF download."""
    if path is not None:
        explicit = Path(path).expanduser()
        if explicit.exists():
            return explicit
        raise ResourceUnavailable(f"Configured path for '{resource}' does not exist: {explicit}")

    if resource not in RESOURCES:
        available = ", ".join(sorted(RESOURCES))
        raise ValueError(f"Unknown resource {resource!r}. Choose from: {available}.")
    spec = RESOURCES[resource]

    subpath = spec.subpath(filename)
    local_data = _local_data_candidate(spec, filename=filename)
    if local_data is not None and _path_has_content(local_data):
        return local_data

    target_repo = repo_id or spec.default_repo
    cached = cache_dir() / spec.repo_type / target_repo.replace("/", "--") / subpath
    if _path_has_content(cached):
        return cached

    candidate_repos = [target_repo]

    # Also check huggingface_hub's local snapshot/file cache when installed, or scan it directly
    try:
        import huggingface_hub
    except ImportError:
        huggingface_hub = None
    if huggingface_hub is not None:
        downloading_dir = spec.is_dir and filename is None
        for cand_repo in candidate_repos:
            try:
                if downloading_dir:
                    local = huggingface_hub.snapshot_download(
                        repo_id=cand_repo,
                        repo_type=spec.repo_type,
                        allow_patterns=[f"{subpath}/**", subpath] if subpath else None,
                        local_files_only=True,
                    )
                    cand = Path(local) / subpath
                    if cand.exists():
                        return cand
                else:
                    local = huggingface_hub.hf_hub_download(
                        repo_id=cand_repo,
                        repo_type=spec.repo_type,
                        filename=subpath,
                        local_files_only=True,
                    )
                    cand = Path(local)
                    if cand.exists():
                        return cand
            except Exception:  # noqa: BLE001, S112 - not cached here, try the next repo
                continue
    else:
        hf_hub_cache = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub")).expanduser()
        prefix = "datasets--" if spec.repo_type == "dataset" else "models--"
        for cand_repo in candidate_repos:
            snaps_dir = hf_hub_cache / f"{prefix}{cand_repo.replace('/', '--')}" / "snapshots"
            if snaps_dir.is_dir():
                for snap in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    cand = snap / subpath
                    if cand.exists():
                        return cand

    offline = os.environ.get("SE_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    if auto_download and not offline:
        result = download(resource, filename=filename, token=token, repo_id=target_repo)
        assert isinstance(result, Path)
        return result

    raise ResourceUnavailable(
        f"Resource '{resource}' is not available locally. "
        f"Run `south_estonian_nltk.download({resource!r})` (with HF_TOKEN or `hf auth login` for gated repos) "
        f"or pass an explicit path."
    )
