"""CALM Console - a dependency-free operating GUI for CALM 2.x.

Runs the real CALM API in-process: materials, surfaces, interface search,
build, potentials, energy, references, interfacial energy, relaxation and
export. Standard library only, so it installs nothing on a login node.

Start it with run.sh, which supplies the interpreter and the two environment
variables CALM needs, then open the printed URL (tunnel it from a laptop with
the ssh line the script prints).
"""

from __future__ import annotations

import fcntl
import getpass
import hashlib
import inspect
import hmac
import io
import json
import mimetypes
import os
import re
import secrets
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import zipfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"

# ---------------------------------------------------------------------------
# CALM import. The console still starts without it so the operator sees a
# diagnosis in the UI instead of a traceback in a terminal they may not be
# watching.
# ---------------------------------------------------------------------------
CALM_IMPORT_ERROR: str | None = None
try:
    import calm  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    calm = None  # type: ignore
    CALM_IMPORT_ERROR = traceback.format_exc(limit=4)


# ---------------------------------------------------------------------------
# Object store. The GUI hands out opaque ids and keeps the live CALM objects
# here; nothing scientific is reconstructed from JSON.
# ---------------------------------------------------------------------------
# Shared model environments and checkpoints: $CALM_SITE_ROOT/envs and /checkpoints.
SITE = Path(os.environ.get("CALM_SITE_ROOT") or f"/p/lustre5/{getpass.getuser()}/CALM")
PROJECTS = Path(os.environ.get("CALM_GUI_PROJECTS") or HERE / "projects")
EXPORTS = Path(os.environ.get("CALM_GUI_EXPORTS") or HERE / "exports")
MODELS = Path(os.environ.get("CALM_GUI_MODELS") or HERE / "models")   # model files sent from the page
BIN = PROJECTS / ".deleted"
# Taken out of the environment at once, so no worker or batch job inherits it.
MP_KEY = os.environ.pop("MP_API_KEY", "").strip()
# Workers and batch jobs inherit this environment, so nothing that looks like a
# credential stays in it. Names only; the values are never read.
for _name in [k for k in os.environ
              if re.search(r"TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_KEY", k, re.I)]:
    del os.environ[_name]


def finite(obj):
    """The same data with NaN and infinities as None, which JSON can carry."""
    if isinstance(obj, float):
        return obj if obj == obj and abs(obj) != float("inf") else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def to_json(obj, **kw) -> str:
    """Strict JSON. A browser cannot read the NaN that Python would write."""
    try:
        return json.dumps(obj, allow_nan=False, **kw)
    except ValueError:
        return json.dumps(finite(obj), allow_nan=False, **kw)


def worker_scope(scope: str) -> str:
    """pot-<settings>-<worker code>, from a scope with or without the second part."""
    code = Path(calm.__file__).parent / "calculators" / "_worker.py"
    return "-".join(scope.split("-")[:2]) + "-" + hashlib.sha256(code.read_bytes()).hexdigest()[:8]


class Store:
    """Live CALM objects by opaque id, backed by a workspace on disk.

    A CALM project is permanently bound to one calculator, so a workspace is a
    directory holding one CALM project per calculator ("scope") plus an index
    that belongs to the console:

        projects/<workspace>/index.json
        projects/<workspace>/geometry/          no calculator involved
        projects/<workspace>/pot-<hash>/        one per registered potential

    Each item records how it can come back after a restart:
        calm    stored by CALM itself and reloaded by name
        recipe  rebuilt by repeating the request (potentials, surface sets)
        none    numbers only; `note` says why CALM would not store it
    """

    SAVABLE = {"material", "bulkopt", "search", "interface", "energy",
               "adhesion", "relaxation", "registry", "partition"}

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[str, dict] = {}
        self.name: str | None = None
        self.dir: Path | None = None

    # -- items -------------------------------------------------------------
    def put(self, kind: str, obj: object, meta: dict, *, scope: str = "geometry",
            recipe: dict | None = None) -> str:
        ident = f"{kind}_{uuid.uuid4().hex[:10]}"
        item = {"id": ident, "kind": kind, "obj": obj, "meta": meta,
                "created": time.time(), "scope": scope, "recipe": recipe,
                "storage": "none", "note": ""}
        with self._lock:
            if recipe is not None:
                item["storage"] = "recipe"
            elif obj is not None and kind in self.SAVABLE and self.dir is not None:
                try:
                    with self._project(scope) as project:
                        project.save(obj, name=ident)
                    item["storage"] = "calm"
                except Exception as exc:
                    item["note"] = f"{type(exc).__name__}: {exc}"
                    print(f"not saved to the workspace: {item['note']}")
            self._items[ident] = item
            self._write_index()
        return ident

    def get(self, ident: str) -> dict:
        with self._lock:
            if ident not in self._items:
                raise KeyError(f"unknown id {ident!r}")
            return self._items[ident]

    def scope(self, ident: str) -> str:
        """The CALM project that new results of this item go to.

        CALM ties a project to one potential, its worker code included. A saved
        potential that is used after a CALM update gets a new project here; what
        was stored before stays readable in the old one.
        """
        item = self.get(ident)
        if item["kind"] == "potential" and item["meta"].get("isolated"):
            return worker_scope(item["scope"])
        return item["scope"]

    def obj(self, ident: str) -> object:
        item = self.get(ident)
        if item["obj"] is not None:
            return item["obj"]
        if item["storage"] == "calm":
            with self._lock, self._project(item["scope"]) as project:
                item["obj"] = project.load(ident)
        elif item["storage"] == "recipe":
            action, body = item["recipe"]["action"], item["recipe"]["body"]
            print(f"rebuilding {item['meta'].get('label', ident)} after a restart")
            item["obj"] = REBUILD[action](body)
        else:
            raise ValueError(
                f"{item['meta'].get('label', ident)} kept its numbers but not its "
                f"structure, so it cannot be reused. {item['note']}".strip())
        return item["obj"]

    def public(self, item: dict) -> dict:
        return {k: item[k] for k in ("id", "kind", "meta", "created", "scope",
                                     "storage", "note")}

    def listing(self, kind: str | None = None) -> list[dict]:
        with self._lock:
            return [self.public(i) for i in self._items.values()
                    if not kind or i["kind"] == kind]

    # -- workspace ---------------------------------------------------------
    @contextmanager
    def _project(self, scope: str):
        """Open, use, close. SQLite handles must not cross job threads."""
        path = self.dir / scope
        if path.exists() or scope == "geometry":
            project = calm.open_project(path)
        else:
            pot = next((i for i in self._items.values()
                        if i["kind"] == "potential" and self.scope(i["id"]) == scope), None)
            if pot is None:
                raise ValueError(f"no registered potential for {scope}")
            project = calm.open_project(path, potential=self.obj(pot["id"]))
        try:
            yield project
        finally:
            project.close()

    def _write_index(self) -> None:
        if self.dir is None:
            return
        rows = [{k: v for k, v in i.items() if k != "obj"} for i in self._items.values()]
        tmp = self.dir / "index.json.tmp"
        tmp.write_text(to_json({"version": 1, "items": rows}, indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / "index.json")

    def open(self, name: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name or ""):
            raise ValueError("Workspace names use letters, digits, - and _ (48 at most)")
        self.attach(PROJECTS / name, name)
        tmp = PROJECTS / ".last.tmp"
        tmp.write_text(name, encoding="utf-8")
        os.replace(tmp, PROJECTS / ".last")

    def attach(self, path: Path, name: str) -> None:
        items: dict[str, dict] = {}
        index = path / "index.json"
        if index.is_file():
            for row in json.loads(index.read_text(encoding="utf-8"))["items"]:
                items[row["id"]] = {"note": "", "meta": {}, "scope": "geometry", "storage": "none",
                                    **row, "obj": None}
        path.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._items, self.name, self.dir = items, name, path
            self._write_index()

    def adopt(self, row: dict, obj: object = None) -> None:
        """Take an item from another workspace under its own id."""
        with self._lock:
            if obj is not None and row["storage"] == "calm":
                with self._project(row["scope"]) as project:
                    project.save(obj, name=row["id"])
            self._items[row["id"]] = {**row, "obj": obj}
            self._write_index()

    @staticmethod
    def workspaces() -> list[str]:
        if not PROJECTS.is_dir():
            return []
        return sorted(p.name for p in PROJECTS.iterdir() if (p / "index.json").is_file())


STORE = Store()


# ---------------------------------------------------------------------------
# Jobs. Every mutating call runs on a worker thread with its output captured,
# so a slow MLIP registration streams progress instead of blocking the page.
# ---------------------------------------------------------------------------
class Job:
    def __init__(self, name: str) -> None:
        self.id = f"job_{uuid.uuid4().hex[:10]}"
        self.name = name
        self.status = "running"
        self.result: dict | None = None
        self.error: str | None = None
        self.raised: Exception | None = None
        self.over = threading.Event()
        self.started = time.time()
        self.finished: float | None = None
        self._log = io.StringIO()
        self._lock = threading.Lock()

    def log_text(self) -> str:
        with self._lock:
            return self._log.getvalue()

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "started": self.started,
            "finished": self.finished,
            "elapsed": (self.finished or time.time()) - self.started,
            "log": self.log_text(),
        }


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
# Held while a request is matched to the open workspace and entered as a job, and
# while the workspace changes, so no job can be saved in a workspace it was not sent to.
OPEN_LOCK = threading.RLock()


_CURRENT = threading.local()
KEEP_JOBS = 200


class _Route(io.TextIOBase):
    """Send each write to the log of the job whose thread made it.

    Swapping sys.stdout per job would mix the logs of jobs that overlap.
    """

    def __init__(self, real) -> None:
        self._real = real

    def write(self, s):  # type: ignore[override]
        job = getattr(_CURRENT, "job", None)
        if job is not None:
            with job._lock:
                job._log.write(s)
        try:
            self._real.write(s)
        except Exception:
            pass
        return len(s)

    def flush(self):  # type: ignore[override]
        try:
            self._real.flush()
        except Exception:
            pass


def start_job(name: str, fn) -> Job:
    job = Job(name)
    with JOBS_LOCK:
        if not isinstance(sys.stdout, _Route):
            sys.stdout, sys.stderr = _Route(sys.__stdout__), _Route(sys.__stderr__)
        JOBS[job.id] = job
        ended = [j for j in JOBS.values() if j.finished]
        for old in sorted(ended, key=lambda j: j.finished)[:max(0, len(ended) - KEEP_JOBS)]:
            del JOBS[old.id]

    def run() -> None:
        _CURRENT.job = job
        try:
            job.result = fn()
            job.status = "done"
        except Exception as exc:
            job.raised = exc
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"[:4000]
            with job._lock:
                job._log.write("\n" + traceback.format_exc())
        finally:
            job.finished = time.time()
            job.over.set()

    threading.Thread(target=run, daemon=True, name=job.id).start()
    return job


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def need_calm():
    if calm is None:
        raise RuntimeError(
            "CALM is not importable in this interpreter. Start the console "
            "through run.sh, which sets PYTHONPATH to the checkout."
        )
    return calm


def miller_of(value) -> tuple[int, int, int]:
    if isinstance(value, str):
        parts = [p for p in value.replace(",", " ").split() if p]
    else:
        parts = list(value)
    if len(parts) != 3:
        raise ValueError("Miller index needs exactly three integers")
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def num(value):
    """JSON-safe number, with non-finite values degraded to None."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def attr(obj, *names, default=None):
    for n in names:
        if hasattr(obj, n):
            try:
                return getattr(obj, n)
            except Exception:
                continue
    return default


def optional(body: dict, key: str, kind=float):
    """A setting left blank means CALM's own default."""
    value = body.get(key)
    return None if value in (None, "") else kind(value)


def given(body: dict, **names) -> dict:
    """Keyword arguments for the settings that were filled in: name=(key, type)."""
    out = {name: optional(body, key, kind) for name, (key, kind) in names.items()}
    return {k: v for k, v in out.items() if v is not None}


def as_list(value) -> list:
    """Coerce to a plain list.

    CALM returns several of these as numpy arrays (``side_a_indices`` is one),
    and ``value or []`` raises on an array with more than one element rather
    than falling back. Test for None explicitly instead of truthiness.
    """
    if value is None:
        return []
    try:
        return [v for v in value]
    except TypeError:
        return [value]


def material_meta(material, label: str) -> dict:
    atoms = material.to_ase() if hasattr(material, "to_ase") else None
    return {
        "label": label,
        "formula": str(attr(material, "formula", default="?")),
        "n_atoms": len(atoms) if atoms is not None else None,
        "scientific_id": str(attr(material, "scientific_id", default=""))[:96],
    }


def outer_elements(surface) -> str:
    """Elements within 0.6 A of the bottom and top of a slab, e.g. "O / Mn O"."""
    atoms = surface.to_ase() if hasattr(surface, "to_ase") else attr(surface, "atoms")
    if atoms is None:
        return ""
    z, sym = atoms.get_positions()[:, 2], atoms.get_chemical_symbols()
    ends = (abs(z - z.min()) < 0.6, abs(z - z.max()) < 0.6)
    return " / ".join(" ".join(sorted({s for s, near in zip(sym, end) if near})) for end in ends)


def surface_row(surface, index: int) -> dict:
    return {
        "index": index,
        "miller": as_list(attr(surface, "miller")),
        "n_atoms": attr(surface, "n_atoms"),
        "area_A2": num(attr(surface, "area")),
        "layers": attr(surface, "layers"),
        "faces": outer_elements(surface),
        "termination": str(attr(surface, "termination_identity", default=""))[:60],
        "formula": str(attr(attr(surface, "material"), "formula", default="")),
    }


def candidate_row(cand, index: int) -> dict:
    return {
        "index": index,
        "rank": attr(cand, "rank", default=index),
        "max_principal_strain": num(attr(cand, "max_principal_strain")),
        "score": num(attr(cand, "score")),
        "n_atoms": attr(cand, "n_atoms", "n_atoms_estimate"),
        "miller_a": as_list(attr(cand, "miller_a")),
        "miller_b": as_list(attr(cand, "miller_b")),
        "buildable": bool(attr(cand, "buildable", default=True)),
        "buildability_reason": str(attr(cand, "buildability_reason", default="") or ""),
        "is_pareto": bool(attr(cand, "is_pareto", default=False)),
        "d_area": num(attr(cand, "d_area")),
        "d_shape": num(attr(cand, "d_shape")),
        "d_gamma_deg": num(attr(cand, "d_gamma_deg")),
    }


CONTACT_LIMIT = 0.75  # of the usual spacing; Cu/Ni at the default 1.5 A gap is 0.80


def contact_check(atoms, side_a) -> dict:
    """Atoms much closer than the same elements sit inside the two crystals.

    A fixed cutoff misses the worst case: two oxygens at 1.3 A are a normal
    O-O bond, and a sign that an oxide interface has started to form O2. The
    usual spacing of a pair is the median, over atoms, of the nearest such
    neighbour on the same side. A few bad pairs do not move a median.
    """
    import numpy as np
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    sym = np.array(atoms.get_chemical_symbols())
    on_a = np.zeros(len(sym), bool)
    on_a[[int(k) for k in side_a]] = True
    i, j, d = neighbor_list("ijd", atoms, 4.0)
    radius = {s: float(covalent_radii[n]) for s, n in zip(sym, atoms.numbers)}

    def usual(x: str, y: str) -> float | None:
        m = (sym[i] == x) & (sym[j] == y) & (on_a[i] == on_a[j])
        near = [d[m & (i == k)].min() for k in np.unique(i[m])]
        return float(np.median(near)) if near else None

    pairs = []
    kinds = sorted(set(sym))
    for n, x in enumerate(kinds):
        for y in kinds[n:]:
            m = (sym[i] == x) & (sym[j] == y)
            if not m.any():
                continue
            ref = usual(x, y)
            if ref is None:  # the elements meet only at the interface
                own = [usual(x, x), usual(y, y)]
                ref = sum(own) / 2 if all(own) else radius[x] + radius[y]
            short = m & (d < CONTACT_LIMIT * ref)
            # neighbor_list gives each pair twice when both ends match the kinds
            count = int(short.sum()) // 2 if x == y else int(short.sum())
            pairs.append({"pair": f"{x}-{y}", "shortest": round(float(d[m].min()), 3),
                          "usual": round(ref, 3), "short": count})
    bad = [p for p in pairs if p["short"]]
    return {"ok": not bad, "short": sum(p["short"] for p in bad), "pairs": pairs}


def interface_meta(iface, label: str) -> dict:
    return {
        "label": label,
        "formula": str(attr(iface, "formula", default="?")),
        "n_atoms": attr(iface, "n_atoms"),
        "area_A2": num(attr(iface, "area_A2", "area")),
        "gap": num(attr(iface, "gap")),
        "periodic_gap": num(attr(iface, "periodic_gap")),
        "alpha": num(attr(iface, "alpha")),
        "miller_a": as_list(attr(iface, "miller_a")),
        "miller_b": as_list(attr(iface, "miller_b")),
        "scientific_id": str(attr(iface, "scientific_id", default=""))[:96],
    }


# ---------------------------------------------------------------------------
# Environment discovery for the Status panel
# ---------------------------------------------------------------------------
def tutorial_names() -> list[str]:
    """The packaged tutorial structures, read from CALM rather than assumed.

    Hardcoding this list got it wrong: there are four, not the two the obvious
    guess produces.
    """
    if calm is None:
        return []
    try:
        from calm.structure import tutorials as _t  # type: ignore

        for cand in ("TUTORIAL_FILES", "_TUTORIAL_FILES", "TUTORIALS", "_TUTORIALS"):
            mapping = getattr(_t, cand, None)
            if isinstance(mapping, dict) and mapping:
                return sorted(mapping)
        src = Path(_t.__file__).read_text(encoding="utf-8")
        found = re.findall(r'^\s*"([a-z0-9_]+)":\s*"[a-z0-9_]+\.json"', src, re.M)
        if found:
            return sorted(set(found))
    except Exception:
        pass
    return ["cu", "ni"]


def discover_environment() -> dict:
    checkout = None
    if calm is not None:
        checkout = str(Path(calm.__file__).resolve().parent.parent)

    recipes: list[dict] = []
    prefixes: list[dict] = []
    if checkout:
        wdir = Path(checkout) / "environments" / "workers"
        if wdir.is_dir():
            for p in sorted(wdir.glob("*.yml")):
                stem = p.stem
                family = stem.split("-")[0]
                platform_tag = stem[len(family) + 1:]
                recipes.append({"name": stem, "family": family,
                                "platform": platform_tag})

    for root in (os.environ.get("CALM_ENV_ROOT"),
                 str(SITE / "envs"),
                 str(Path.home() / "calm-envs")):
        if not root:
            continue
        rp = Path(root)
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if (d / "bin" / "python").exists():
                prefixes.append({"name": d.name, "path": str(d)})
        break

    checkpoints: list[dict] = []
    for root in (os.environ.get("CALM_CHECKPOINT_ROOT"),
                 str(SITE / "checkpoints")):
        if not root:
            continue
        rp = Path(root)
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if d.name.startswith("SHA256SUMS"):
                continue
            try:
                size = d.stat().st_size if d.is_file() else None
            except OSError:
                size = None
            checkpoints.append({"name": MISNAMED.get(d.name, d.name), "path": str(d),
                                "is_dir": d.is_dir(), "size": size})
        break

    if MODELS.is_dir():
        checkpoints += [{"name": f"{f.name} (yours)", "path": str(f), "is_dir": False,
                         "size": f.stat().st_size}
                        for f in sorted(MODELS.iterdir()) if f.is_file() and not f.name.endswith(".part")]

    families: list[str] = []
    if calm is not None:
        try:
            from calm.calculators import isolated as _iso  # type: ignore

            src = Path(_iso.__file__).read_text(encoding="utf-8")
            for token in ("ase", "mace", "chgnet", "sevennet", "nequip",
                          "grace", "uma", "mattersim", "orb", "matgl", "pet", "nequix"):
                if f'"{token}"' in src:
                    families.append(token)
        except Exception:
            families = []

    return {
        "calm_version": getattr(calm, "__version__", None) if calm else None,
        "calm_import_error": CALM_IMPORT_ERROR,
        "checkout": checkout,
        "python": platform.python_version(),
        "executable": sys.executable,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "recipes": recipes,
        "prefixes": prefixes,
        "checkpoints": checkpoints,
        "families": sorted(set(families)),
        "ready": [r for r in cpu_ready() if r["family"] in families],
        "tutorial_structures": tutorial_names(),
        "materials_project": bool(MP_KEY),
        "features": {"cut": can_cut(), "metrics": scan_metrics(), "molecules": hasattr(getattr(calm, "Surface", None), "diagnose_molecular_cut")},
        "conventions": [
            "work_of_separation_unrelaxed_surfaces",
            "work_of_adhesion_relaxed_surfaces",
            "interface_excess_strained_bulk",
        ],
    }


# ---------------------------------------------------------------------------
# Actions. Each returns a JSON-safe dict and is wrapped in a job.
# ---------------------------------------------------------------------------
def text_format(text: str) -> str:
    """Tell a pasted CIF, XYZ and POSCAR apart."""
    if re.search(r"^\s*_cell_length_a\b", text, re.M | re.I):
        return "cif"
    return "xyz" if re.fullmatch(r"\s*[0-9]+\s*", text.lstrip("\ufeff").splitlines()[0]) and "Lattice=" in text else "vasp"


def act_material(body: dict) -> dict:
    c = need_calm()
    if not isinstance(body.get("label") or "", str):
        raise ValueError("The label must be text")
    source = body.get("source", "tutorial")
    if source == "tutorial":
        name = body.get("name", "cu")
        atoms = c.tutorial_structure(name)
        label = body.get("label") or f"{name} (tutorial)"
    elif source == "text":
        text = body.get("text", "")
        if not text.strip():
            raise ValueError("Paste a structure first")
        fmt = body.get("format") or text_format(text)
        if fmt == "xyz":
            fmt = "extxyz"    # the plain reader drops the Lattice that makes a crystal of it
        from ase.io import read as ase_read  # type: ignore

        buf = io.StringIO(text)
        atoms = ase_read(buf, format=fmt)
        label = body.get("label") or "pasted structure"
    elif source == "mp":
        ident = str(body.get("mp_id", ""))
        if not MP_ID.fullmatch(ident):
            raise ValueError("Search Materials Project and choose a row first")
        found = mp_get(material_ids=ident, _fields="material_id,formula_pretty,structure")
        if not found:
            raise ValueError(f"Materials Project has no {ident}")
        atoms = mp_atoms(found[0]["structure"])
        label = body.get("label") or f"{found[0].get('formula_pretty', '')} {ident}".strip()
    elif source == "file":
        path = Path(body.get("path", "")).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"No such structure file: {path}")
        from ase.io import read as ase_read  # type: ignore

        atoms = ase_read(str(path))
        label = body.get("label") or path.name
    else:
        raise ValueError(f"Unknown material source {source!r}")

    material = c.Material.from_ase(atoms)
    meta = material_meta(material, label)
    ident = STORE.put("material", material, meta)
    return {"id": ident, "meta": meta}


def stores_heads(checkpoint) -> bool:
    try:
        with zipfile.ZipFile(checkpoint) as archive:
            return any(b"heads" in archive.read(n) for n in archive.namelist() if n.endswith("/data.pkl"))
    except (OSError, TypeError, zipfile.BadZipFile):
        return True


def model_head(family, head, checkpoint=None) -> str | None:
    """MACE, Orb and SevenNet-Omni take a head; CALM refuses one for the rest.

    CALM compares a MACE head exactly. Newer files store their heads and name a
    single one "default"; the 2023 files store none, and MACE calls it "Default".
    """
    head = str(head or "").strip()
    if family == "mace":
        return head or ("default" if stores_heads(checkpoint) else "Default")
    if family == "orb":
        if not head.startswith("orb_"):
            raise ValueError("Orb needs its architecture in the head field, e.g. orb_v3_conservative_inf_omat")
        return head
    if family == "sevennet":
        return head or None    # the training set, for the Omni files only
    return None


def slab_size(body: dict) -> dict:
    """CALM takes a thickness in Angstrom or a layer count, not both."""
    thick = optional(body, "thickness")
    return {"thickness": thick} if thick is not None else {"layers": int(body.get("layers") or 4)}


def act_thickness(body: dict) -> dict:
    """What a thickness means in layers, for every cut of both faces. Builds nothing."""
    c = need_calm()
    rows = []
    for side in ("a", "b"):
        for row in c.preview_thickness(STORE.obj(body[f"material_{side}"]),
                                       miller=miller_of(body[f"miller_{side}"]),
                                       thickness=float(body["thickness"])):
            rows.append({"side": side.upper(), "index": len([x for x in rows if x["side"] == side.upper()]),
                         "bottom": str(row["termination_bottom"]), "top": str(row["termination_top"]),
                         **{k: {f: row[k][f] for f in ("layers", "thickness_A", "n_atoms", "within_layer_limit")}
                            for k in ("minimum", "exact", "generation")}})
    return {"rows": rows, "thickness": float(body["thickness"])}


def can_cut() -> bool:
    """Cutting at a chosen height came with CALM 2.0.1."""
    return calm is not None and "cut_phase" in inspect.signature(calm.generate_surfaces).parameters


def scan_metrics() -> list[str]:
    """What this CALM version can minimise in a strain scan."""
    out = []
    for name in ("gamma_eV_per_A2", "total_energy_eV", "potential_energy_density_eV_per_A2"):
        try:
            need_calm().StrainPartitionSettings(target_metric=name).resolve_metric()
            out.append(name)
        except Exception:
            pass
    return out


def make_surfaces(body: dict):
    c = need_calm()
    kwargs: dict = {"miller": miller_of(body.get("miller", "1 1 1")),
                    "vacuum": float(body.get("vacuum", 0.0) or 0.0)}
    kwargs.update(slab_size(body))
    if optional(body, "cut_phase") is not None:
        if not can_cut():
            raise ValueError("This CALM version cannot cut at a chosen height; it needs 2.0.1 or later")
        kwargs["cut_phase"] = float(body["cut_phase"])
    return c.generate_surfaces(STORE.obj(body["material_id"]), **kwargs)


def act_surfaces(body: dict) -> dict:
    miller = miller_of(body.get("miller", "1 1 1"))
    collection = make_surfaces(body)
    meta = {
        "label": f"{STORE.get(body['material_id'])['meta']['formula']} "
                 f"({''.join(str(m) for m in miller)})",
        "miller": list(miller),
        "count": len(collection),
        "rows": [surface_row(collection[i], i) for i in range(len(collection))],
        "material_id": body["material_id"],
    }
    ident = STORE.put("surfaces", collection, meta, scope=STORE.scope(body["material_id"]),
                      recipe={"action": "surfaces", "body": body})
    return {"id": ident, "meta": meta}


def act_search(body: dict) -> dict:
    c = need_calm()
    sa = STORE.obj(body["surfaces_a"])[int(body.get("index_a", 0))]
    sb = STORE.obj(body["surfaces_b"])[int(body.get("index_b", 0))]
    t0 = time.perf_counter()
    result = c.search_interfaces(sa, sb, settings=search_settings(c, body))
    meta = search_meta(result, (as_list(attr(sa, "miller")), as_list(attr(sb, "miller"))),
                       time.perf_counter() - t0)
    # what it came from, so the page can put the whole chain back
    meta.update({k: body[k] for k in ("surfaces_a", "surfaces_b")},
                **{f"material_{s}": STORE.get(body[f"surfaces_{s}"])["meta"].get("material_id") for s in "ab"},
                **{f"index_{s}": int(body.get(f"index_{s}", 0)) for s in "ab"})
    ident = STORE.put("search", result, meta,
                      scope=scope_of_pair(body["surfaces_a"], body["surfaces_b"]))
    return {"id": ident, "meta": meta}


def act_build(body: dict) -> dict:
    c = need_calm()
    result = STORE.obj(body["search_id"])
    index, cands = int(body.get("index", 0)), list(getattr(result, "candidates", []))
    if not 0 <= index < len(cands):
        raise ValueError(f"That search has no candidate {index}")
    cand = cands[index]
    settings = c.BuildSettings(
        strain_partition=body.get("strain_partition", "both"),
        alpha=float(body.get("alpha", 0.5)),
        gap=float(body.get("gap", 1.5)),
        periodic_gap=optional(body, "periodic_gap"),
        translation=(float(body.get("shift_a") or 0), float(body.get("shift_b") or 0)),
    )
    iface = cand.build(settings=settings)
    meta = interface_meta(iface, f"candidate #{index}")
    meta["from_search"] = body["search_id"]
    meta["candidate_index"] = index
    ident = STORE.put("interface", iface, meta, scope=STORE.scope(body["search_id"]))
    return {"id": ident, "meta": meta}


def make_potential(body: dict):
    c = need_calm()
    family = body.get("family", "ase")
    if family == "ase":
        model = str(body.get("model") or "EMT")
        pot = c.Potential("ase", model)
        meta = {"label": f"ase / {model}", "family": "ase", "model": model,
                "device": "cpu", "dtype": "float64", "isolated": False}
    else:
        prefix = body.get("prefix")
        if not prefix:
            raise ValueError("An isolated worker needs a prefix")
        kwargs = {
            "prefix": prefix,
            "device": body.get("device", "cpu"),
            "dtype": body.get("dtype", "float32"),
            "timeout": float(body.get("timeout", 900)),
        }
        if body.get("checkpoint"):
            kwargs["checkpoint"] = body["checkpoint"]
        head = model_head(body.get("family"), body.get("head"), body.get("checkpoint"))
        if head:
            kwargs["head"] = head
        # Asking for a GPU that a CPU run will not use took 17 to over 45 s on a
        # login node. Hide it from CPU workers, and undo only what was set here.
        if kwargs["device"] == "cpu":
            os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
        elif os.environ.get("HIP_VISIBLE_DEVICES") == "-1":
            del os.environ["HIP_VISIBLE_DEVICES"]
        t0 = time.perf_counter()
        pot = c.Potential.isolated(family, **kwargs)
        meta = {
            # Two models of one family must never read the same: the file and head are part of the name.
            "label": " / ".join(x for x in (family, Path(str(body.get("checkpoint") or "")).name[:60],
                                            head, kwargs["device"], kwargs["dtype"]) if x),
            "family": family,
            "prefix": prefix,
            "checkpoint": body.get("checkpoint"),
            "device": kwargs["device"],
            "dtype": kwargs["dtype"],
            "head": body.get("head"),
            "isolated": True,
            "cold_s": time.perf_counter() - t0,
        }
    return pot, meta


def act_potential(body: dict) -> dict:
    pot, meta = make_potential(body)
    key = json.dumps({k: meta.get(k) for k in
                      ("family", "model", "prefix", "checkpoint", "device", "dtype", "head")},
                     sort_keys=True)
    scope = "pot-" + hashlib.sha256(key.encode()).hexdigest()[:12]
    if meta["isolated"]:
        scope = worker_scope(scope)
    ident = STORE.put("potential", pot, meta, scope=scope,
                      recipe={"action": "potential", "body": body})
    return {"id": ident, "meta": meta}


def act_energy(body: dict) -> dict:
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    t0 = time.perf_counter()
    res = c.evaluate_energy(iface, potential=pot)
    elapsed = time.perf_counter() - t0
    payload = {
        "total_energy_eV": num(attr(res, "total_energy_eV")),
        "status": str(attr(res, "status", default="")),
        "elapsed": elapsed,
        "area_A2": num(attr(iface, "area_A2", "area")),
        "n_atoms": attr(iface, "n_atoms"),
        "interface_id": body["interface_id"],
        "potential_id": body["potential_id"],
    }
    payload["calculator"] = STORE.get(body["potential_id"])["meta"]["label"]
    ident = STORE.put("energy", res, {"label": "single point", **payload},
                      scope=STORE.scope(body["potential_id"]))
    payload["id"] = ident
    return payload


def act_adhesion(body: dict) -> dict:
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    formula = body.get("formula", "work_of_separation_unrelaxed_surfaces")
    n_interfaces = int(body.get("n_interfaces", 2))
    conv = c.EnergyConvention(formula=formula, n_interfaces=n_interfaces)

    t0 = time.perf_counter()
    energy = c.evaluate_energy(iface, potential=pot)
    # A relaxed interface is only a valid reference target together with the
    # evidence of its relaxation, so hand CALM the result rather than the atoms.
    evidence = STORE.get(body["interface_id"])["meta"].get("relaxation_id")
    target = STORE.obj(evidence) if evidence else iface
    extra = {}
    if formula == "work_of_adhesion_relaxed_surfaces":
        extra["surface_relaxation"] = c.RelaxSettings(
            fmax=float(body.get("surface_fmax") or 0.05), steps=int(body.get("surface_steps") or 500))
    if formula != "interface_excess_strained_bulk":
        extra.update(given(body, reference_vacuum=("reference_vacuum", float)))
    refs = c.evaluate_reference_energies(target, convention=conv, potential=pot, **extra)
    derived = c.derive_interfacial_energy(energy, refs, convention=conv)
    elapsed = time.perf_counter() - t0

    payload = {
        "formula": formula,
        "n_interfaces": n_interfaces,
        "quantity": str(attr(derived, "quantity", default="")),
        "value_eV_per_A2": num(attr(derived, "value_eV_per_A2")),
        "value_J_per_m2": num(attr(derived, "value_J_per_m2")),
        "numerator_eV": num(attr(derived, "numerator_eV")),
        "normalization_area_A2": num(attr(derived, "normalization_area_A2")),
        "total_energy_eV": num(attr(energy, "total_energy_eV")),
        "elapsed": elapsed,
        "interface_id": body["interface_id"],
        "potential_id": body["potential_id"],
    }
    payload["calculator"] = STORE.get(body["potential_id"])["meta"]["label"]
    ident = STORE.put("adhesion", derived, {"label": payload["quantity"], **payload},
                      scope=STORE.scope(body["potential_id"]))
    payload["id"] = ident
    return payload


def act_relax(body: dict) -> dict:
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    settings = c.RelaxSettings(
        fmax=float(body.get("fmax", 0.05)),
        steps=int(body.get("steps", 200)),
        relax_cell=bool(body.get("relax_cell", False)),
    )
    film, keep = None, {"retention": "history"}
    if body.get("keep_frames"):
        film = f"{uuid.uuid4().hex}.traj"
        frames_dir().mkdir(exist_ok=True)
        keep = {"retention": "trajectory", "trajectory": str(frames_dir() / film)}
    t0 = time.perf_counter()
    res = c.relax_interface(iface, potential=pot, settings=settings, **keep)
    return store_relaxation(res, settings, time.perf_counter() - t0, body["potential_id"], body["interface_id"], film)


HISTORY_POINTS = 200


def frames_dir() -> Path:
    return STORE.dir / "trajectories"


def thin(items: list, limit: int) -> list:
    """Evenly spaced, with the first and the last always among them."""
    if len(items) <= limit:
        return items
    return [items[round(i * (len(items) - 1) / (limit - 1))] for i in range(limit)]


def history_of(res) -> list:
    """[step, energy in eV, largest force in eV/A] along an optimisation."""
    steps = as_list(attr(attr(res, "retained"), "history"))
    return [[int(s.step), num(s.energy_eV), num(s.max_force_eV_per_A)] for s in thin(steps, HISTORY_POINTS)]


def act_frames(body: dict) -> dict:
    """The kept frames of a relaxation, at most 120 of them, for the viewer."""
    from ase.io import read as ase_read  # type: ignore

    meta = STORE.get(body["relaxation_id"])["meta"]
    path = frames_dir() / str(meta.get("film") or "none")
    if not meta.get("film") or not path.is_file():
        raise ValueError("The frames of this relaxation were not kept. Tick \"keep every step\" and relax again.")
    every = list(enumerate(ase_read(str(path), index=":")))
    return {"total": len(every), "frames": [
        {"step": i, "positions": [[round(float(x), 4) for x in row] for row in a.get_positions()],
         "cell": [[round(float(x), 5) for x in row] for row in a.get_cell()]} for i, a in thin(every, 120)],
        "relaxed_interface_id": next((i["id"] for i in STORE.listing("interface")
                                      if i["meta"].get("relaxation_id") == body["relaxation_id"]), None)}


def store_relaxation(res, settings, elapsed: float, potential_id: str, made_from: str, film: str | None = None) -> dict:
    relaxed = attr(res, "interface", "terminal_interface")
    # Field names read off RelaxationResult rather than guessed: the energy
    # lives on .retained, not on the result itself.
    retained = attr(res, "retained")
    payload = {
        "elapsed": elapsed,
        "fmax": settings.fmax,
        "steps": settings.steps,
        "relax_cell": settings.relax_cell,
        "converged": bool(attr(res, "converged", default=False)),
        "n_steps": attr(res, "n_steps"),
        "status": str(attr(res, "status", default="")),
        "termination_reason": str(attr(res, "termination_reason", default="")),
        "max_force_eV_per_A": num(attr(res, "max_force_eV_per_A")),
        "final_energy_eV": num(attr(retained, "energy_eV")) if retained is not None else None,
        "history": history_of(res),
        "film": film,
    }
    payload["calculator"] = STORE.get(potential_id)["meta"]["label"]
    scope = STORE.scope(potential_id)
    payload["id"] = STORE.put("relaxation", res, {"label": "relaxation", **payload}, scope=scope)
    if relaxed is not None:
        meta = interface_meta(relaxed, "relaxed" if payload["converged"] else "partly relaxed")
        meta.update(relaxation_id=payload["id"], made_from=made_from)
        payload["relaxed_interface_id"] = STORE.put("interface", relaxed, meta, scope=scope)
        payload["relaxed_meta"] = meta
    return payload


def pick_object(body: dict):
    """The object an item holds; for a set of surfaces, the termination asked for."""
    ident = body.get("object_id") or body.get("interface_id")
    kind, obj = STORE.get(ident)["kind"], STORE.obj(ident)
    if kind == "surfaces":
        index = int(body.get("index") or 0)
        if not 0 <= index < len(obj):
            raise ValueError(f"That face has no termination {index}")
        obj = obj[index]
    elif kind not in ("material", "interface"):
        raise ValueError("Choose a crystal, a surface or an interface")
    return kind, obj


def atoms_of(obj):
    if hasattr(obj, "to_ase"):
        return obj.to_ase()
    atoms = attr(obj, "atoms")
    return atoms() if callable(atoms) else atoms


def act_structure(body: dict) -> dict:
    """Positions and cell for the 3D viewer. No science, just geometry."""
    kind, obj = pick_object(body)
    atoms = atoms_of(obj)
    if atoms is None:
        raise ValueError("That object carries no atoms")
    positions = [[num(x) for x in row] for row in atoms.get_positions()]
    side_a = as_list(attr(obj, "side_a_indices"))
    return {
        "kind": kind,
        "symbols": list(atoms.get_chemical_symbols()),
        "positions": positions,
        "cell": [[num(x) for x in row] for row in atoms.get_cell()],
        "side_a": [int(i) for i in side_a],
        "side_b": [int(i) for i in as_list(attr(obj, "side_b_indices"))],
        "contacts": contact_check(atoms, side_a) if kind == "interface" else None,
        "n_atoms": len(positions),
        "formula": atoms.get_chemical_formula(),
    }


# What the page shows of CALM's description, in this order. The keys are CALM's.
FACTS = {
    "material": ["reduced_formula", "n_atoms", "spacegroup_symbol", "spacegroup_number", "crystal_system",
                 "lattice_a_A", "lattice_b_A", "lattice_c_A", "alpha_deg", "beta_deg", "gamma_deg",
                 "cell_volume_A3", "volume_per_atom_A3", "mass_density_g_cm3"],
    "surfaces": ["formula", "miller", "termination_bottom", "termination_top", "symmetric_termination", "n_atoms",
                 "layers", "slab_thickness_A", "area_A2", "cell_height_A", "vacuum_A", "bulk_composition_compatible",
                 "excess_composition"],
    "interface": ["reduced_formula", "stage", "n_atoms", "composition_a", "composition_b", "area_A2", "cell_height_A",
                  "contacts", "gap_A", "periodic_gap_A", "alpha", "strain_a_rms", "strain_b_rms", "registry_u", "registry_v"],
}


def act_details(body: dict) -> dict:
    """CALM's own description of a crystal, a surface or an interface."""
    kind, obj = pick_object(body)
    frame = body.get("frame") or "source"
    facts = obj.characterize(frame=frame) if kind == "material" else obj.characterize()
    units, notes, rows = facts.get("units") or {}, facts.get("definitions") or {}, []

    def text(value):
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.5g}"
        if isinstance(value, dict):
            return " ".join(f"{k}{v:g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in value.items()) or "none"
        if isinstance(value, (list, tuple)):
            deep = any(isinstance(v, (list, tuple)) for v in value)
            return ", ".join(" on ".join(map(str, v)) for v in value) if deep else " ".join(map(str, value))
        return str(value)

    for key in FACTS[kind]:
        if facts.get(key) is not None:
            name = re.sub(r"_(A2|A3|A|deg|g_cm3)$", "", key).replace("_", " ")
            unit = units.get(key, "")
            rows.append({"name": name, "value": text(facts[key]), "unit": "" if unit == "1" else str(unit),
                         "note": str(notes.get(key, ""))})
    return {"kind": kind, "rows": rows, "frame": frame if kind == "material" else None}


def act_single_point(body: dict) -> dict:
    """Energy, forces and stress of one crystal as it stands."""
    import numpy as np

    material, pot = STORE.obj(body["material_id"]), STORE.obj(body["potential_id"])
    if STORE.get(body["material_id"])["kind"] != "material":
        raise ValueError("Choose a crystal")
    t0, stress = time.perf_counter(), None
    try:
        got = material.single_point(potential=pot, properties=("energy", "forces", "stress"))["properties"]
        stress = [num(x) * EV_A3_TO_GPA for x in np.asarray(got["stress"]).ravel()]
    except Exception as exc:    # some models give no stress
        print(f"without stress: {type(exc).__name__}: {exc}")
        got = material.single_point(potential=pot, properties=("energy", "forces"))["properties"]
    n = len(got["forces"])
    return {"energy_eV": num(got["energy"]), "energy_per_atom_eV": num(got["energy"]) / n, "n_atoms": n,
            "max_force_eV_per_A": num(np.linalg.norm(got["forces"], axis=1).max()),
            "stress_GPa": stress, "pressure_GPa": None if stress is None else -sum(stress[:3]) / 3,
            "calculator": STORE.get(body["potential_id"])["meta"]["label"], "elapsed": time.perf_counter() - t0}


def act_coverage(body: dict) -> dict:
    """Elements of the loaded crystals the potential is known not to cover."""
    pot, missing, known = STORE.obj(body["potential_id"]), set(), True
    for ident in body.get("materials") or []:
        found = pot.unsupported_elements(STORE.obj(ident).to_ase())
        known = known and found is not None
        missing |= set(found or ())
    return {"missing": sorted(missing), "known": known}


def bond_limits(text: str) -> dict:
    """"P-S 2.4, S-O 1.7" as {("P", "S"): 2.4, ...}."""
    from ase.data import atomic_numbers  # type: ignore

    limits = {}
    for part in filter(str.strip, re.split(r"[,;\n]+", str(text or ""))):
        found = re.fullmatch(r"\s*([A-Z][a-z]?)\s*-\s*([A-Z][a-z]?)\s+([0-9.]+)\s*", part)
        if not found or not set(found.groups()[:2]) <= set(atomic_numbers) or not 0 < float(found[3]) <= 5:
            raise ValueError(f"Write each bond as two elements and its longest length in Å (5 at most), e.g. P-S 2.4. Not understood: {part.strip()}")
        limits[found[1], found[2]] = float(found[3])
    if not limits:
        raise ValueError("Say which bonds must stay whole, e.g. P-S 2.4")
    return limits


def molecules(atoms, limits: dict) -> dict:
    """The bonds of each molecule, as CALM asks for them: (i, j, cell shift), one direction."""
    from ase.neighborlist import neighbor_list  # type: ignore

    bonds = [(int(i), int(j), tuple(int(x) for x in shift))
             for i, j, shift in zip(*neighbor_list("ijS", atoms, limits))]
    group = list(range(len(atoms)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i, j, _ in bonds:
        group[root(i)] = root(j)
    out: dict[str, list] = {}
    for i, j, shift in bonds:
        if (i, j, shift) <= (j, i, tuple(-x for x in shift)):
            out.setdefault(f"molecule {root(i)}", []).append((i, j, shift))
    if not out:
        raise ValueError("No bond that short between those elements in this crystal")
    return out


def act_molecule_check(body: dict) -> dict:
    """Does a chosen termination cut through a molecule?"""
    limits, rows = bond_limits(body.get("bonds")), []
    for side in ("a", "b"):
        surface = STORE.obj(body[f"surfaces_{side}"])[int(body.get(f"index_{side}") or 0)]
        row = {"side": side.upper(), "molecules": None, "intact": None, "cut": None, "detail": ""}
        try:
            source = surface.material.to_ase()
            groups = molecules(source, limits)
            told = surface.diagnose_molecular_cut(source=source, groups=groups)
            row.update(molecules=len(groups), intact=bool(told["declared_bonds_intact"]), cut=len(told["breaks"]))
        except Exception as exc:
            row["detail"] = ("The bonds named join repeats of the cell without end, so this is not a molecule CALM can follow"
                             if "folds distinct sites" in str(exc) else str(exc))
        rows.append(row)
    return {"rows": rows}


def export_path(stem: str, suffix: str) -> Path:
    # CALM refuses to overwrite, so each file is named for the moment it was written.
    EXPORTS.mkdir(parents=True, exist_ok=True)
    return EXPORTS / f"{stem}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}{suffix}"


def written(paths) -> dict:
    return {"paths": [str(p) for p in paths], "files": [Path(p).name for p in paths]}


FORMATS = {"vasp": ".vasp", "cif": ".cif", "extxyz": ".xyz"}


def act_export(body: dict) -> dict:
    """POSCAR with CALM's companion file, read back and checked against the object.

    CIF, XYZ and the standard cells of a crystal are written by ASE, with no
    companion: CALM checks only its own POSCAR of the stored cell.
    """
    c = need_calm()
    kind, obj = pick_object(body)
    form, frame = body.get("format") or "vasp", body.get("frame") or "source"
    if form not in FORMATS or frame not in ("source", "conventional", "primitive"):
        raise ValueError("Unknown format")
    stem = body["object_id"] + (f"-{int(body.get('index') or 0)}" if kind == "surfaces" else "")
    if form == "vasp" and (frame == "source" or kind != "material"):
        path = export_path(stem, ".vasp")
        paths = c.export(obj, str(path), metadata="json")
        return {**written(paths), "verified": bool(c.verify_export(str(path), source=obj))}
    from ase.io import write as ase_write  # type: ignore

    atoms = getattr(obj, f"{frame}_atoms")() if kind == "material" and frame != "source" else atoms_of(obj).copy()
    atoms.calc, atoms.info = None, {}
    for name in set(atoms.arrays) - {"numbers", "positions"}:
        del atoms.arrays[name]
    path = export_path(stem + ("" if frame == "source" else f"-{frame}"), FORMATS[form])
    ase_write(str(path), atoms, format=form, **({"direct": True, "sort": True} if form == "vasp" else {}))
    return {**written([path]), "verified": False}


def act_table(body: dict) -> dict:
    """CALM's own table of a search, a registry search or a strain scan, every column."""
    c, obj = need_calm(), STORE.obj(body["object_id"])
    path = export_path(body["object_id"], ".csv")
    if hasattr(obj, "write_table"):
        obj.write_table(str(path))
    elif hasattr(obj, "to_rows"):
        c.export(obj.to_rows(), str(path))
    else:
        raise ValueError("CALM keeps no table for this item")
    return written([path])


def act_rename(body: dict) -> dict:
    name = " ".join(str(body.get("name") or "").split())[:80]
    with STORE._lock:
        meta = STORE.get(body["object_id"])["meta"]
        if name:
            meta["name"] = name
        else:
            meta.pop("name", None)
        STORE._write_index()
    return workspace_state()


def act_check_exports(body: dict) -> dict:
    """Has any exported POSCAR of this object been changed since it was written?"""
    c = need_calm()
    obj, rows = STORE.obj(body["object_id"]), []
    for path in sorted(EXPORTS.glob(f"{body['object_id']}-*.vasp")):
        try:
            c.verify_export(str(path), source=obj)
            rows.append({"file": path.name, "status": "match", "detail": ""})
        except Exception as exc:
            rows.append({"file": path.name, "status": "problem", "detail": f"{type(exc).__name__}: {exc}"})
    if not rows:
        raise ValueError("No POSCAR of this item has been exported from this page")
    return {"rows": rows}


# Own energies. CALM accepts outside reference energies only from the very
# calculator that gave the interface energy, so numbers from DFT cannot pass
# through it. This works from three energies and says where they came from.
EV_A2_TO_J_M2 = 16.02176634
EV_A3_TO_GPA = 160.2176634


def isolated_slab(iface, side: str, vacuum: float):
    """One side of the interface alone, its atoms unmoved, with vacuum above and below."""
    import numpy as np

    atoms = iface.atoms() if callable(iface.atoms) else iface.atoms
    index = [int(i) for i in (iface.side_a_indices if side == "a" else iface.side_b_indices)]
    slab, cell = atoms[index], np.array(atoms.cell)
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    height = slab.positions @ normal
    cell[2] = normal * (np.ptp(height) + 2 * vacuum)
    slab.set_cell(cell, scale_atoms=False)
    slab.positions += normal * (vacuum - height.min())
    slab.info, slab.pbc = {}, True
    slab.set_constraint()
    return slab


def act_reference_files(body: dict) -> dict:
    from ase.io import write as ase_write  # type: ignore

    iface = STORE.obj(body["interface_id"])
    vacuum = float(body.get("reference_vacuum") or 10)
    if vacuum <= 0:
        raise ValueError("The vacuum must be positive")
    whole = (iface.atoms() if callable(iface.atoms) else iface.atoms).copy()
    whole.info = {}
    whole.set_constraint()
    paths = []
    for name, atoms in (("interface", whole), ("slab-A", isolated_slab(iface, "a", vacuum)),
                        ("slab-B", isolated_slab(iface, "b", vacuum))):
        path = export_path(f"{body['interface_id']}-{name}", ".vasp")
        ase_write(str(path), atoms, format="vasp", direct=True, vasp5=True)
        paths.append(path)
    return written(paths)


def act_own_energies(body: dict) -> dict:
    iface = STORE.obj(body["interface_id"])
    source = str(body.get("source") or "").strip()
    if not source:
        raise ValueError("Say where the energies come from, e.g. VASP PBE+U, 520 eV")
    e_int, e_a, e_b = (num(body.get(k)) for k in ("e_interface", "e_a", "e_b"))
    if None in (e_int, e_a, e_b):
        raise ValueError("Give all three total energies in eV")
    area = num(attr(iface, "area_A2", "area"))
    value = num((e_a + e_b - e_int) / (2 * area))
    if value is None:
        raise ValueError("Those energies do not give a finite result")
    payload = {"formula": "(E_A + E_B - E_interface) / 2A", "n_interfaces": 2,
               "quantity": "work_of_separation, your energies", "value_eV_per_A2": value,
               "value_J_per_m2": value * EV_A2_TO_J_M2, "numerator_eV": e_a + e_b - e_int,
               "normalization_area_A2": area, "total_energy_eV": e_int, "e_a": e_a, "e_b": e_b,
               "elapsed": 0.0, "interface_id": body["interface_id"], "calculator": source[:120], "own": True}
    payload["id"] = STORE.put("adhesion", None, {"label": payload["quantity"], **payload},
                              scope=STORE.scope(body["interface_id"]))
    return payload


# Materials Project. The key comes from MP_API_KEY when the console starts. It
# is sent to this one address, never stored, and never shown.
MP_URL = "https://api.materialsproject.org/materials/summary/"
MP_ID = re.compile(r"mp-(?:[0-9]{1,12}|[a-z]{1,16})")   # mp-149; the site now answers with letters, mp-aaaaaaft


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect would carry the key to another address


def mp_get(**query) -> list[dict]:
    if not MP_KEY:
        raise RuntimeError("No Materials Project key. Start the console with MP_API_KEY set.")
    ask = urllib.request.Request(f"{MP_URL}?{urlencode(query)}",
                                 headers={"X-API-KEY": MP_KEY, "Accept": "application/json",
                                          "User-Agent": "calm-console"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(ask, timeout=60) as reply:
            return json.loads(reply.read()).get("data") or []
    except urllib.error.HTTPError as exc:
        why = {401: "the key was not accepted", 403: "the key was not accepted",
               429: "too many requests; wait a minute"}.get(exc.code, "the site refused the request")
        raise RuntimeError(f"Materials Project answered {exc.code}: {why}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Materials Project: {exc.reason}") from None


def act_mp_search(body: dict) -> dict:
    text = re.sub(r"\s+", "", str(body.get("query", "")))
    fields = "material_id,formula_pretty,symmetry,energy_above_hull,nsites,is_stable,theoretical"
    if MP_ID.fullmatch(text):
        found = mp_get(material_ids=text, _fields=fields)
    elif re.fullmatch(r"(?:[A-Z][a-z]?\d*){1,12}", text):
        found = mp_get(formula=text, _fields=fields, _limit=200)
    else:
        raise ValueError("Give a formula such as MnO2, or an id such as mp-149")
    rows = [{"id": d["material_id"], "formula": d.get("formula_pretty"),
             "space_group": (d.get("symmetry") or {}).get("symbol"), "nsites": d.get("nsites"),
             "above_hull": num(d.get("energy_above_hull")), "stable": bool(d.get("is_stable")),
             "observed": d.get("theoretical") is False} for d in found]
    rows.sort(key=lambda x: (x["above_hull"] is None, x["above_hull"] or 0))
    return {"rows": rows}


def mp_atoms(structure: dict):
    from ase import Atoms  # type: ignore

    symbols = []
    for site in structure["sites"]:
        if len(site["species"]) != 1 or abs(site["species"][0].get("occu", 1) - 1) > 1e-6:
            raise ValueError("This entry has partly filled sites, which CALM cannot use")
        symbols.append(site["species"][0]["element"])
    return Atoms(symbols, scaled_positions=[x["abc"] for x in structure["sites"]],
                 cell=structure["lattice"]["matrix"], pbc=True)


# Deleting. CALM checks its own references before it lets a name go; the
# console adds the links only it knows about. Workspaces and run folders move to
# a bin first.
def act_delete(body: dict) -> dict:
    run = body.get("run")
    folder = None
    if run:
        folder = run_dir(run)
        if read_json(folder / "run.json").get("state") not in FLUX_ENDED | {"NOT SUBMITTED"}:
            raise RuntimeError("That run has not ended. Cancel it first.")
    with STORE._lock:
        items = STORE._items
        ids = {i["id"] for i in items.values() if i["meta"].get("run") == run} if run else set(body.get("ids") or [])
        if not ids and not run:
            raise ValueError("Choose something to delete")
        for ident in ids:
            STORE.get(ident)
        users = []
        for other in items.values():
            if other["id"] in ids:
                continue
            links = json.dumps([other.get("recipe"), other["meta"].get("relaxation_id"), other["meta"].get("source_id")])
            if any(ident in links for ident in ids):
                users.append(other["meta"].get("label") or other["id"])
        if users:
            raise RuntimeError(f"Still needed by: {', '.join(sorted(set(users))[:6])}. Delete those first.")
        groups: dict[str, list[str]] = {}
        for ident in ids:
            if items[ident]["storage"] == "calm":
                groups.setdefault(items[ident]["scope"], []).append(ident)
        for scope, names in groups.items():  # look at everything before changing anything
            with STORE._project(scope) as project:
                known = set(project.names())
                groups[scope] = names = [n for n in names if n in known]
                view = project.preview_cleanup(names=names) if names else None
                if view is not None and view.blocked:
                    labels = sorted({items[n]["meta"].get("label", n) for n in view.blocked})
                    raise RuntimeError(f"Later work still uses {', '.join(labels[:6])}. Delete that work first, "
                                       "or delete both together.")
        for scope, names in groups.items():
            if names:
                with STORE._project(scope) as project:
                    project.apply_cleanup(project.preview_cleanup(names=names))
        for ident in ids:
            film = items[ident]["meta"].get("film")
            if film:
                (frames_dir() / Path(film).name).unlink(missing_ok=True)
            del items[ident]
        STORE._write_index()
        if folder is not None:
            to_bin(folder, f"{STORE.name}-run-{run}")
    print(f"deleted {len(ids)} items")
    return {"deleted": len(ids), "state": workspace_state()}


def to_bin(path: Path, name: str) -> Path:
    BIN.mkdir(parents=True, exist_ok=True)
    target = BIN / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    os.rename(path, target)
    return target


def act_delete_workspace(body: dict) -> dict:
    name = str(body.get("name", ""))
    with OPEN_LOCK:
        if name not in STORE.workspaces():
            raise ValueError("No such workspace")
        if name == STORE.name:
            raise RuntimeError("That workspace is open. Open another one first.")
        for info in (PROJECTS / name / "flux").glob("*/run.json"):
            if read_json(info).get("state") not in FLUX_ENDED | {"NOT SUBMITTED"}:
                raise RuntimeError("A GPU run in it may still be going. Open it, let the run end or cancel it, then try again.")
        where = to_bin(PROJECTS / name, name)
    return {"moved_to": str(where), "state": workspace_state()}


def bin_contents() -> dict:
    found = [p for p in BIN.iterdir()] if BIN.is_dir() else []
    size = sum(f.stat().st_size for p in found for f in p.rglob("*") if f.is_file() and not f.is_symlink())
    return {"count": len(found), "bytes": size}


def act_empty_bin(body: dict) -> dict:
    before = bin_contents()
    if body.get("count") != before["count"]:
        raise RuntimeError("The bin changed since you looked. Check it and try again.")
    for path in list(BIN.iterdir()) if BIN.is_dir() else []:
        shutil.rmtree(path)
    return {"freed": before["bytes"], "count": before["count"]}


def act_trace(body: dict) -> dict:
    """What a saved item was made from, and what was made from it, as CALM records it."""
    item = STORE.get(body["object_id"])
    if item["storage"] != "calm":
        raise ValueError("CALM did not store this item, so it has no recorded history")
    rows = []
    with STORE._lock, STORE._project(item["scope"]) as project:
        for way in ("upstream", "downstream"):
            unnamed = 0
            for node in project.lineage(item["id"], direction=way).nodes:
                names = [str(n) for n in as_list(node["names"])]
                if item["id"] in names:
                    continue
                mine = next((STORE._items[n]["meta"].get("label") for n in names if n in STORE._items), None)
                if mine is None and node["kind"] == "interface_candidate":
                    unnamed += 1  # a search keeps dozens; one line says so
                    continue
                rows.append({"way": way, "kind": str(node["kind"]).replace("_", " "),
                             "label": mine or "", "id": str(node["content_id"])[-12:]})
            if unnamed:
                rows.append({"way": way, "kind": "interface candidate", "label": f"{unnamed} in all", "id": ""})
        counts = {k: v for k, v in project.summary().items() if isinstance(v, int)}
    return {"label": item["meta"].get("label", ""), "rows": rows, "counts": counts}


def search_settings(c, body: dict):
    return c.SearchSettings(
        max_principal_strain=float(body.get("max_principal_strain", 0.1)),
        max_atoms=int(body.get("max_atoms", 1000)),
        max_supercell_index=int(body.get("max_supercell_index", 12)),
        max_candidates=int(body.get("max_candidates", 25)),
        mismatch_weight=float(body.get("mismatch_weight", 0.5)),
        **given(body, cond_max=("cond_max", float), surface_symmetry_mode=("symmetry_mode", str),
                surface_symprec=("symprec", float), surface_angle_tolerance=("angle_tolerance", float),
                surface_metric_tolerance=("metric_tolerance", float)),
    )


def search_meta(result, millers, elapsed: float | None) -> dict:
    cands = list(getattr(result, "candidates", []) or [])
    return {
        "label": " / ".join("".join(str(m) for m in hkl) for hkl in millers),
        "rows": [candidate_row(cd, i) for i, cd in enumerate(cands)],
        "n_admitted": attr(result, "n_admitted"),
        "n_retained": attr(result, "n_retained"),
        "complete": bool(attr(result, "complete", default=False)),
        "elapsed": elapsed,
    }


def restore_symmetry(start, relaxed):
    """Put an optimised crystal back on the symmetry of the crystal it started from.

    Rounding in a float32 model leaves a cubic cell off cubic by about 1e-5, and
    CALM then refuses to cut surfaces, because it looks for a stacking repeat to
    1e-8. The cell metric and the positions are averaged over the operations of the
    starting crystal. A larger change means the crystal really left that symmetry,
    so it is kept as it is. Returns the atoms and the largest strain and shift.
    """
    import numpy as np
    import spglib
    ops = spglib.get_symmetry((start.cell.array, start.get_scaled_positions(), start.numbers), symprec=1e-5)
    cell, frac = relaxed.cell.array, relaxed.get_scaled_positions(wrap=False)
    if ops is None or len(start) != len(relaxed) or (start.numbers != relaxed.numbers).any():
        return None
    turns, shifts = ops["rotations"].astype(float), ops["translations"]
    metric = np.mean([w.T @ (cell @ cell.T) @ w for w in turns], axis=0)
    lower = np.linalg.cholesky(metric)
    u, _, vt = np.linalg.svd(lower.T @ cell)  # the orientation closest to the relaxed cell
    new_cell = lower @ u @ vt
    first, total = start.get_scaled_positions(wrap=False), np.zeros_like(frac)
    for w, t in zip(turns, shifts):
        moved, image = first @ w.T + t, frac @ w.T + t
        for i in range(len(frac)):
            gap = moved[i] - first
            gap -= np.round(gap)
            same = np.linalg.norm(gap @ start.cell.array, axis=1) + 1e6 * (start.numbers != start.numbers[i])
            j = int(same.argmin())
            step = image[i] - frac[j]
            total[j] += step - np.round(step)  # each site is hit once per operation
    step = total / len(turns)
    strain = float(abs(np.linalg.solve(cell, new_cell) - np.eye(3)).max())
    shift = float(np.linalg.norm(step @ cell, axis=1).max())
    if strain > 1e-3 or shift > 0.01:
        return None
    out = relaxed.copy()
    out.calc = None
    out.set_cell(new_cell, scale_atoms=False)
    out.set_scaled_positions(frac + step)
    return out, strain, shift


def tidy_symmetry(c, res, pot, settings):
    """Restore the symmetry, then let the potential certify that crystal itself.

    Later steps need CALM's own record of an optimisation, so the restored crystal
    goes through it again. It is used only if it needs no further step.
    """
    fixed = restore_symmetry(res.input_material.to_ase(), res.material.to_ase())
    if fixed is None or max(fixed[1:]) < 1e-9:
        return res, None
    atoms, strain, shift = fixed
    again = c.optimize_bulk(c.Material.from_ase(atoms), potential=pot, settings=settings, retention="history")
    if not again.converged or again.material is None or int(again.n_steps):
        return res, None
    note = f"put back on its own symmetry: largest cell change {strain:.1e}, largest atom shift {shift:.1e} \u00c5"
    print(note)
    return again, note


def act_optimize(body: dict) -> dict:
    """Relax one bulk with the registered potential; keep the new Material."""
    c = need_calm()
    source = STORE.get(body["material_id"])
    pot_item = STORE.get(body["potential_id"])
    pot = STORE.obj(body["potential_id"])
    t0 = time.perf_counter()
    settings = c.BulkOptimizationSettings(
        fmax=float(body.get("fmax", 0.001)), steps=int(body.get("steps", 500)),
        relax_cell=bool(body.get("relax_cell", True)),
        **given(body, optimizer=("optimizer", str)))
    res = c.optimize_bulk(STORE.obj(body["material_id"]), potential=pot, settings=settings, retention="history")
    taken, tidy, history = int(res.n_steps), None, history_of(res)
    if res.converged and res.material is not None:
        res, tidy = tidy_symmetry(c, res, pot, settings)
    before = [num(x) for x in STORE.obj(body["material_id"]).to_ase().cell.cellpar()]
    payload = {
        "label": f"{source['meta']['formula']} bulk",
        "calculator": pot_item["meta"]["label"],
        "converged": bool(res.converged),
        "n_steps": taken,
        "symmetry": tidy,
        "final_energy_eV": num(res.final_energy_eV),
        "max_force_eV_per_A": num(res.max_atomic_force_eV_per_A),
        "termination_reason": str(res.termination_reason),
        "cell_before": before,
        "history": history,
        "elapsed": time.perf_counter() - t0,
    }
    scope = STORE.scope(body["potential_id"])
    if res.converged and res.material is not None:
        after = [num(x) for x in res.material.to_ase().cell.cellpar()]
        payload["cell_after"] = after
        base = source["meta"]["label"].split(" · ")[0]
        meta = material_meta(res.material, f"{base} · optimised {pot_item['meta']['label']}")
        meta["optimised_with"] = pot_item["meta"]["label"]
        meta["source_id"] = source["meta"].get("source_id") or body["material_id"]
        meta["cell_input"] = before
        payload["material"] = {
            "id": STORE.put("material", res.material, meta, scope=scope), "meta": meta}
    payload["id"] = STORE.put(
        "bulkopt", res, {k: v for k, v in payload.items() if k != "material"}, scope=scope)
    return payload


def miller_list(text: str) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for part in re.split(r"[;\n]+", str(text)):
        if part.strip():
            hkl = miller_of(part)
            if hkl not in out:
                out.append(hkl)
    if not out:
        raise ValueError("Give at least one Miller index, separated by semicolons")
    return out


MAX_PAIRS = 36  # a login node is shared; each pair is a full search


def termination_list(text, faces: list) -> dict:
    """One termination number per face, in the same order; blank where a face has only one."""
    if not str(text or "").strip():
        return {}
    parts = [p.strip() for p in str(text).split(";")]
    if len(parts) != len(faces) or not all(p == "" or p.isdigit() for p in parts):
        raise ValueError(f"Give one termination number for each of the {len(faces)} faces, separated by "
                         "semicolons. Leave a place empty where a face has only one.")
    return {face: int(p) for face, p in zip(faces, parts) if p}


def run_sweep(body: dict):
    c = need_calm()
    a, b = miller_list(body["millers_a"]), miller_list(body["millers_b"])
    if len(a) * len(b) > MAX_PAIRS:
        raise ValueError(f"{len(a) * len(b)} pairs asked for; this page runs at most {MAX_PAIRS}")
    return c.search_orientations(
        STORE.obj(body["material_a"]), STORE.obj(body["material_b"]),
        millers_a=a, millers_b=b, **slab_size(body),
        **{f"shifts_{side}": cuts for side, faces in (("a", a), ("b", b))
           if (cuts := termination_list(body.get(f"cuts_{side}"), faces))},
        settings=search_settings(c, body))


def act_sweep(body: dict) -> dict:
    t0 = time.perf_counter()
    sweep = run_sweep(body)
    rows = []
    for r in sweep.to_rows():
        found = sweep.searches.get(r["pair"])
        strains = [s for s in (num(attr(cd, "max_principal_strain"))
                               for cd in (found.candidates if found else [])) if s is not None]
        rows.append({
            "miller_a": list(r["pair"][0]), "miller_b": list(r["pair"][1]),
            "status": r["status"], "error": r["error"],
            "n_admitted": r["n_admitted"], "n_retained": r["n_retained"],
            "min_strain": min(strains) if strains else None,
        })
    meta = {
        "label": f"{len(rows)} orientation pairs", "rows": rows,
        "millers_a": [list(m) for m in miller_list(body["millers_a"])],
        "millers_b": [list(m) for m in miller_list(body["millers_b"])],
        "elapsed": time.perf_counter() - t0,
    }
    ident = STORE.put("sweep", sweep, meta, scope=scope_of_pair(body["material_a"], body["material_b"]),
                      recipe={"action": "sweep", "body": body})
    return {"id": ident, "meta": meta}


def act_sweep_pick(body: dict) -> dict:
    """Turn one cell of a sweep into the current search. Nothing is re-run."""
    sweep = STORE.obj(body["sweep_id"])
    pair = (miller_of(body["miller_a"]), miller_of(body["miller_b"]))
    found = sweep.searches.get(pair)
    if found is None:
        raise ValueError(f"No completed search for {pair[0]} on {pair[1]}")
    meta = search_meta(found, pair, None)
    made = (STORE.get(body["sweep_id"]).get("recipe") or {}).get("body", {})
    meta.update({k: made.get(k) for k in ("material_a", "material_b")})
    ident = STORE.put("search", found, meta, scope=STORE.scope(body["sweep_id"]))
    return {"id": ident, "meta": meta}


def same_worker(body: dict) -> None:
    """Refuse to mix a potential with items its earlier worker code made.

    CALM treats the same model under changed worker code as another calculator.
    It would run, then decline to save, or fail later with a message about
    calculators. Saying so first costs nothing.
    """
    if STORE.dir is None or not isinstance(body.get("potential_id"), str):
        return
    try:
        want = STORE.scope(body["potential_id"])
    except Exception:
        return
    if not want.startswith("pot-"):
        return
    for key, ident in body.items():
        if key == "potential_id" or not key.endswith("_id") or not isinstance(ident, str):
            continue
        try:
            have = STORE.get(ident)["scope"]
        except Exception:
            continue
        if have.startswith("pot-") and have != want and have.split("-")[1] == want.split("-")[1]:
            raise ValueError("That item was made with this potential before CALM's worker code changed, "
                             "and CALM will not combine the two. Optimise both crystals again with this "
                             "potential and rebuild the interface. The old results stay readable.")


def scope_of_pair(a: str, b: str) -> str:
    """Two bulks tuned with one calculator live in its project."""
    scopes = {STORE.scope(a), STORE.scope(b)} - {"geometry"}
    return scopes.pop() if len(scopes) == 1 else "geometry"


def store_interface(iface, label: str, scope: str, made_from: str) -> dict:
    meta = {**interface_meta(iface, label), "made_from": made_from}
    return {"id": STORE.put("interface", iface, meta, scope=scope), "meta": meta}


def act_registry(body: dict) -> dict:
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    scope = STORE.scope(body["potential_id"])
    seed = body.get("seed")
    t0 = time.perf_counter()
    res = c.search_registry(iface, potential=pot, settings=c.RegistrySettings(
        steps=int(body.get("steps", 100)),
        seed=int(seed) if seed not in (None, "") else None,
        translation_step=optional(body, "translation_step")))
    points = [{"x": num(s.translation[0]), "y": num(s.translation[1]),
               "value": num(s.objective_value), "status": str(s.status)}
              for s in res.samples]
    cell = iface.to_ase().get_cell() if hasattr(iface, "to_ase") else iface.atoms.get_cell()
    best = res.best_point
    payload = {
        "label": "registry search", "calculator": STORE.get(body["potential_id"])["meta"]["label"],
        "status": str(res.status), "points": points, "n_accepted": int(res.n_accepted),
        "seed": int(res.effective_seed), "objective": str(res.objective),
        "cell": [[num(cell[0][0]), num(cell[0][1])], [num(cell[1][0]), num(cell[1][1])]],
        "best": None if best is None else
                {"x": num(best.translation[0]), "y": num(best.translation[1]),
                 "value": num(best.objective_value)},
        "start_value": points[0]["value"] if points else None,
        "elapsed": time.perf_counter() - t0,
    }
    payload["id"] = STORE.put("registry", res, dict(payload), scope=scope)
    if res.best_interface is not None:
        payload["interface"] = store_interface(res.best_interface, "best registry", scope, body["interface_id"])
    return payload


def act_partition(body: dict) -> dict:
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    scope = STORE.scope(body["potential_id"])
    n = max(3, min(21, int(body.get("points", 9))))
    metric = body.get("metric") or "gamma_eV_per_A2"
    extra = {"convention": c.EnergyConvention(formula="interface_excess_strained_bulk", n_interfaces=2)} \
        if metric == "gamma_eV_per_A2" else {}
    t0 = time.perf_counter()
    res = c.scan_strain_partition(
        iface, potential=pot, **extra,
        settings=c.StrainPartitionSettings(
            target_metric=metric,
            alphas=tuple(round(i / (n - 1), 6) for i in range(n))))
    best = res.best_point
    payload = {
        "label": "strain partition", "metric": metric, "calculator": STORE.get(body["potential_id"])["meta"]["label"],
        "status": str(res.status),
        "points": [{"alpha": num(p.alpha), "value": num(p.objective_value),
                    "status": str(p.status), "failure": p.failure} for p in res.points],
        "best": None if best is None else {"alpha": num(best.alpha), "value": num(best.objective_value)},
        "elapsed": time.perf_counter() - t0,
    }
    payload["id"] = STORE.put("partition", res, dict(payload), scope=scope)
    if best is not None and res.best_interface is not None:
        payload["interface"] = store_interface(
            res.best_interface, f"alpha {best.alpha:g}", scope, body["interface_id"])
    return payload


MAX_GAPS = 12


def gap_list(value) -> list[float]:
    gaps = sorted({round(float(x), 4) for x in re.split(r"[\s,;]+", str(value).strip()) if x})
    if any(num(g) is None for g in gaps):
        raise ValueError("Gaps must be ordinary numbers")
    if not 3 <= len(gaps) <= MAX_GAPS:
        raise ValueError(f"Give 3 to {MAX_GAPS} different gaps in Angstrom, e.g. 1.6 1.8 2.0 2.2 2.4")
    if gaps[0] <= 0:
        raise ValueError("Gaps must be positive")
    return gaps


def act_gapscan(body: dict) -> dict:
    """The same contact rebuilt at several gaps, compared by total energy.

    CALM keeps the cell height that the starting gap sets, so nothing later
    corrects a poor gap. Every rebuild holds the same atoms in the same in-plane
    cell, which makes the total energies directly comparable.
    """
    c = need_calm()
    iface = STORE.obj(body["interface_id"])
    pot = STORE.obj(body["potential_id"])
    scope = STORE.scope(body["potential_id"])
    if attr(iface, "candidate") is None:
        raise ValueError("This interface does not record how it was built, so it cannot be rebuilt at another gap")
    gaps, fixed = gap_list(body.get("gaps", "")), optional(body, "periodic_gap")
    relax = bool(body.get("relax_each"))
    settings = c.RelaxSettings(fmax=float(body.get("fmax") or 0.05), steps=int(body.get("steps") or 300))
    base, t0, rows, kept = iface.settings, time.perf_counter(), [], {}
    for gap in gaps:
        row = {"gap": gap, "periodic_gap": gap if fixed is None else fixed, "energy_eV": None,
               "converged": None, "contacts_ok": None, "shortest": None, "error": None}
        try:
            built = iface.candidate.build(settings=c.BuildSettings(
                strain_partition=base.strain_partition, alpha=base.alpha, gap=gap,
                periodic_gap=row["periodic_gap"], translation=tuple(base.translation)))
            res, t1 = None, time.perf_counter()
            if relax:
                res = c.relax_interface(built, potential=pot, settings=settings, retention="history")
                final = attr(res, "interface", "terminal_interface")
                row["converged"] = bool(res.converged)
                row["energy_eV"] = num(attr(attr(res, "retained"), "energy_eV"))
            else:
                final = built
                row["energy_eV"] = num(c.evaluate_energy(built, potential=pot).total_energy_eV)
            check = contact_check(final.atoms() if callable(final.atoms) else final.atoms, final.side_a_indices)
            row["contacts_ok"] = check["ok"]
            row["shortest"] = min((p["shortest"] / p["usual"] for p in check["pairs"]), default=None)
            kept[gap] = (built, res, time.perf_counter() - t1)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        print(f"gap {gap:g}: " + (row["error"] or f"{row['energy_eV']:.5f} eV"
              + ("" if row["converged"] in (None, True) else ", not converged")
              + ("" if row["contacts_ok"] else ", atoms too close")), flush=True)
        rows.append(row)
    # With the second gap held, only one contact changes with the scanned gap.
    contacts = 2 if fixed is None else 1
    area = num(attr(iface, "area_A2", "area"))
    have = [x for x in rows if x["energy_eV"] is not None]
    if not have:
        raise RuntimeError(f"No gap gave an energy. {rows[0]['error']}")
    low = min(x["energy_eV"] for x in have)
    for x in rows:
        x["value"] = None if x["energy_eV"] is None else (x["energy_eV"] - low) / (contacts * area)
    usable = [x for x in have if x["contacts_ok"] and x["converged"] in (None, True)]
    best = min(usable, key=lambda x: x["energy_eV"]) if usable else None
    payload = {
        "label": "gap scan" + (", relaxed" if relax else ""), "rows": rows, "relaxed": relax,
        "calculator": STORE.get(body["potential_id"])["meta"]["label"], "area_A2": area,
        "contacts_varied": contacts,
        "best": None if best is None else {"gap": best["gap"], "periodic_gap": best["periodic_gap"], "value": best["value"]},
        # A lowest point at either end says only that the true one may lie outside.
        "at_edge": best is not None and best["gap"] in (gaps[0], gaps[-1]),
        "elapsed": time.perf_counter() - t0,
    }
    payload["id"] = STORE.put("gapscan", None, dict(payload), scope=scope)
    if best is None:
        payload["note"] = "Every gap ended unconverged or with atoms too close"
        return payload
    built, res, spent = kept[best["gap"]]
    payload["interface"] = store_interface(built, f"gap {best['gap']:g}", scope, body["interface_id"])
    if res is not None:
        done = store_relaxation(res, settings, spent, body["potential_id"], payload["interface"]["id"])
        payload["relaxed_interface_id"] = done.get("relaxed_interface_id")
        payload["relaxed_meta"] = done.get("relaxed_meta")
    return payload


def act_compare(body: dict) -> dict:
    """One fixed geometry, several potentials. One failure does not stop the rest."""
    rows = []
    for pid in body["potential_ids"]:
        label = STORE.get(pid)["meta"]["label"]
        print(f"evaluating with {label}")
        try:
            r = act_adhesion({**body, "potential_id": pid})
            rows.append({"potential": label, "value_eV_per_A2": r["value_eV_per_A2"],
                         "value_J_per_m2": r["value_J_per_m2"], "elapsed": r["elapsed"],
                         "error": None})
        except Exception as exc:
            rows.append({"potential": label, "value_eV_per_A2": None, "value_J_per_m2": None,
                         "elapsed": None, "error": f"{type(exc).__name__}: {exc}"})
    meta = {"label": f"{len(rows)} potentials compared", "rows": rows,
            "formula": body.get("formula"), "interface_id": body["interface_id"]}
    return {"id": STORE.put("compare", None, meta), "meta": meta}


MAX_BATCH = 12


def act_batch(body: dict) -> dict:
    """Build, relax if asked, and measure several candidates of one search.

    Every step is the ordinary action, so each structure and energy is saved as if
    it had been made by hand. One failure does not stop the rest.
    """
    picks = list(dict.fromkeys(int(i) for i in body.get("indices") or []))
    if not 1 <= len(picks) <= MAX_BATCH:
        raise ValueError(f"Choose 1 to {MAX_BATCH} candidates")
    found = STORE.get(body["search_id"])["meta"]["rows"]
    if any(not 0 <= i < len(found) for i in picks):
        raise ValueError("That search has no such candidate")
    rows = []
    for index in picks:
        row = {"index": index, "rank": found[index]["rank"], "n_atoms": found[index]["n_atoms"],
               "strain": found[index]["max_principal_strain"], "interface_id": None, "converged": None,
               "contacts_ok": None, "value_eV_per_A2": None, "value_J_per_m2": None, "error": None}
        print(f"candidate {row['rank']}", flush=True)
        try:
            row["interface_id"] = act_build({**body["build"], "search_id": body["search_id"], "index": index})["id"]
            if body.get("relax"):
                done = act_relax({**(body.get("relaxation") or {}), "interface_id": row["interface_id"],
                                  "potential_id": body["potential_id"]})
                row["converged"] = done["converged"]
                row["interface_id"] = done.get("relaxed_interface_id") or row["interface_id"]
            obj = STORE.obj(row["interface_id"])
            row["contacts_ok"] = contact_check(atoms_of(obj), obj.side_a_indices)["ok"]
            if row["converged"] is False:
                raise RuntimeError("the relaxation did not converge, so no energy was worked out")
            energy = act_adhesion({**(body.get("energy") or {}), "interface_id": row["interface_id"],
                                   "potential_id": body["potential_id"]})
            row.update({k: energy[k] for k in ("value_eV_per_A2", "value_J_per_m2")})
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(row["error"], flush=True)
        rows.append(row)
    meta = {"label": f"{len(rows)} candidates", "rows": rows, "relaxed": bool(body.get("relax")),
            "formula": (body.get("energy") or {}).get("formula"), "search_id": body["search_id"],
            "calculator": STORE.get(body["potential_id"])["meta"]["label"]}
    return {"id": STORE.put("batch", None, meta), "meta": meta}


PLOT_LOCK = threading.Lock()  # pyplot state is global


def draw_figure(make, name: str, form: str = "svg") -> dict:
    """One of CALM's own figures. SVG goes to the page; PNG and PDF become files."""
    if form not in ("svg", "png", "pdf"):
        raise ValueError("Choose svg, png or pdf")
    with PLOT_LOCK:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        view = make()
        try:
            if form != "svg":
                path = export_path(name, "." + form)
                view.figure.savefig(str(path), dpi=300, bbox_inches="tight")
                return written([path])
            buf = io.StringIO()
            view.figure.savefig(buf, format="svg", bbox_inches="tight")
        finally:
            plt.close(view.figure)
    return {"svg": buf.getvalue(), "name": f"{name}.svg"}


def act_plot(body: dict) -> dict:
    """CALM's own figure for an object, of the kind asked for."""
    c, ident = need_calm(), body["object_id"]
    item, kind = STORE.get(ident), body.get("kind") or None
    axes = given(body, x=("x", str), y=("y", str))
    if kind == "provenance":
        if item["storage"] != "calm":
            raise ValueError("CALM did not store this item, so it has no recorded history")
        with STORE._lock, STORE._project(item["scope"]) as project:
            line = project.lineage(ident)
        make = line.plot
    elif kind == "energies":    # every result of the same quantity in this workspace
        rows = [i for i in STORE.listing(item["kind"]) if i["storage"] == "calm"
                and i["meta"].get("quantity") == item["meta"].get("quantity")]
        many = [STORE.obj(i["id"]) for i in rows]
        make = lambda: c.plot(many, "energy", **axes)  # noqa: E731
    elif item["kind"] == "sweep":
        make = STORE.obj(ident).plot
    else:
        obj = pick_object(body)[1] if item["kind"] == "surfaces" and kind == "structure" else STORE.obj(ident)
        make = lambda: c.plot(obj, kind, **axes)  # noqa: E731
    return draw_figure(make, ident, body.get("format") or "svg")


def act_pool(body: dict) -> dict:
    """Several saved searches as one population, with the best of all of them."""
    ids = list(dict.fromkeys(body.get("ids") or []))
    if len(ids) < 2:
        raise ValueError("Choose at least two searches")
    if any(STORE.get(i)["kind"] != "search" for i in ids):
        raise ValueError("Choose saved searches only")
    scopes = {STORE.get(i)["scope"] for i in ids}
    if len(scopes) > 1:
        raise ValueError("These searches used crystals optimised with different potentials, so CALM keeps them apart")
    with STORE._lock, STORE._project(scopes.pop()) as project:
        pooled = project.compare_searches(ids)
        places: dict[str, int] = {}
        rows = []
        for row in pooled.to_rows():
            at = places[row["search"]] = places.get(row["search"], -1) + 1
            if row["pooled_pareto"]:
                rows.append({"search_id": row["search"], "index": at, "label": STORE.get(row["search"])["meta"]["label"],
                             **{k: STORE.get(row["search"])["meta"]["rows"][at].get(k)
                                for k in ("rank", "max_principal_strain", "n_atoms")}})
        total = sum(places.values()) + len(places)
        drawn = draw_figure(pooled.plot, "pooled", "svg")
    return {**drawn, "rows": rows, "total": total}


def act_manifest(body: dict) -> dict:
    """CALM's reproducibility manifest, one per calculator project."""
    paths = []
    scopes = sorted({i["scope"] for i in STORE.listing() if i["storage"] == "calm"})
    if not scopes:
        raise ValueError("Nothing is saved in this workspace yet")
    with STORE._lock:
        for scope in scopes:
            target = export_path(f"{STORE.name}-{scope}", ".manifest.json")
            with STORE._project(scope) as project:
                project.export_manifest(target)
            paths.append(target)
    return written(paths)


def act_check_manifests(body: dict) -> dict:
    """Compare the latest manifest of each project here with today's software and files."""
    c = need_calm()
    rows = []
    for scope in sorted({i["scope"] for i in STORE.listing() if i["storage"] == "calm"}):
        mine = re.compile(re.escape(f"{STORE.name}-{scope}-") + r"\d{8}-\d{6}(-[0-9a-f]{4})?\.manifest\.json")
        found = sorted((p for p in EXPORTS.glob(f"{STORE.name}-{scope}-*.manifest.json") if mine.fullmatch(p.name)),
                       key=lambda p: p.stat().st_mtime)
        if not found:
            continue
        pot, note = None, ""
        item = next((i for i in STORE.listing("potential")
                     if scope in (i["scope"], STORE.scope(i["id"]))), None)
        if item is not None and item["meta"].get("device") == "cuda":
            note = "GPU potential: its worker cannot be checked from a login node"
        elif item is not None:
            pot = STORE.obj(item["id"])
        res = c.verify_manifest(found[-1], potential=pot)
        tally: dict[str, int] = {}
        for check in res["checks"]:
            tally[str(check["status"])] = tally.get(str(check["status"]), 0) + 1
        bad = [str(check["item"]) for check in res["checks"] if check["status"] not in ("match", "unverifiable")]
        unsure = [str(check["item"]) for check in res["checks"] if check["status"] == "unverifiable"]
        rows.append({"file": found[-1].name, "status": str(res["status"]), "tally": tally,
                     "detail": "; ".join(bad[:5]) or note or ("CALM cannot check: " + ", ".join(unsure[:5]) if unsure else ""),
                     "project": item["meta"]["label"] if item else "geometry"})
    if not rows:
        raise ValueError("Write a manifest first")
    return {"rows": rows}


def act_workspace(body: dict) -> dict:
    if not isinstance(body.get("name"), str):
        raise ValueError("Give the workspace a name")
    with OPEN_LOCK:
        with JOBS_LOCK:
            busy = [j.name for j in JOBS.values() if j.status == "running" and j.name != "workspace"]
        if busy:
            raise RuntimeError(f"Wait for the running job first: {', '.join(busy)}")
        STORE.open(body["name"].strip())
        return workspace_state()


def workspace_state() -> dict:
    with STORE._lock:   # name and items from the same workspace
        here = {"workspace": STORE.name, "path": str(STORE.dir), "items": STORE.listing()}
    return {**here, "workspaces": STORE.workspaces(), "bin": bin_contents()}


REBUILD = {
    "potential": lambda body: make_potential(body)[0],
    "surfaces": lambda body: make_surfaces(body),
    "sweep": run_sweep,
}


# ---------------------------------------------------------------------------
# GPU runs. One Flux job takes both crystals through the whole chain with one
# potential. It works in its own copy of a workspace, so the page stays usable
# while the job waits, and its results are brought in afterwards.
#
#   projects/<workspace>/flux/<run>/request.json    the steps, fixed at submission
#                                   run.json        job id and scheduler state
#                                   progress.json   written by the job
#                                   job.log         the job's output
#                                   work/           the job's own workspace
# ---------------------------------------------------------------------------
GPU_QUEUE = "pdebug"
GPU_NODE_CAP = 8        # nodes this user may hold in GPU_QUEUE, over all projects
_PROJECTS_LOCK = None
GPU_LOCK = threading.RLock()
FLUX_ENDED = {"COMPLETED", "FAILED", "CANCELED", "TIMEOUT", "LOST"}


# A copy of the MACE-MPA-0 medium file may exist under the file name of MACE-MP-0, and
# work saved from it is rebuilt from that path. The file is left alone; the label shown
# is the model's real name.
MISNAMED = {"mace-mp-0-medium.model": "mace-mpa-0-medium.model (old copy named mp-0)"}


def right_name(name: str) -> str:
    return name.replace("MACE-MP-0 medium, ", "MACE-MPA-0 medium, ").replace("mace-mp-0-medium.model", "mace-mpa-0-medium.model")


def cpu_ready() -> list[dict]:
    """Models that passed CALM's worker checks on the CPU here, if still installed."""
    envs = Path(os.environ.get("CALM_ENV_ROOT") or str(SITE / "envs"))
    ckpt = Path(os.environ.get("CALM_CHECKPOINT_ROOT") or str(SITE / "checkpoints"))
    models = (
        ("uma", "UMA-S-1.2.1 (PBE)", "uma", "calm-worker-uma", "uma-s-1p2p1.pt", "float32", None),
        ("umar2", "UMA-S-1.2.1 r2SCAN", "uma", "calm-worker-uma", "uma-s-1p2p1-ft-r2scan.pt", "float32", None),
        ("petxl", "PET-OAM XL", "pet", "calm-worker-pet-rocm", "pet-oam-xl-v1.0.0.ckpt", "float32", None),
        ("petl", "PET-OAM L", "pet", "calm-worker-pet-rocm", "pet-oam-l-v0.1.1.ckpt", "float32", None),
        ("petmad", "PET-MAD S r2SCAN", "pet", "calm-worker-pet-rocm", "pet-mad-s-v2.0.0.ckpt", "float32", None),
        ("nequix", "Nequix OAM-1 PFT", "nequix", "calm-worker-nequix", "nequix-oam-1-pft.nqx", "float32", None),
        ("nequipxl", "NequIP-OAM-XL", "nequip", "calm-worker-nequip-rocm", "nequip-oam-xl-0.1-cpu-torch270.nequip.pth", "float32", None),
        ("grace", "GRACE-1L-OMAT", "grace", "calm-worker-grace", "GRACE-1L-OMAT", "float64", None),
        ("omni", "SevenNet-Omni (mpa)", "sevennet", "calm-worker-sevennet", "checkpoint_sevennet_omni.pth", "float32", "mpa"),
        ("omnir2", "SevenNet-Omni (matpes_r2scan)", "sevennet", "calm-worker-sevennet", "checkpoint_sevennet_omni.pth", "float32", "matpes_r2scan"),
        ("omni12", "SevenNet-Omni-i12 (mpa)", "sevennet", "calm-worker-sevennet", "checkpoint_sevennet_omni_i12.pth", "float32", "mpa"),
        ("l3i5", "SevenNet-l3i5", "sevennet", "calm-worker-sevennet", "checkpoint_l3i5.pth", "float32", None),
        ("sevennet", "SevenNet-0", "sevennet", "calm-worker-sevennet", "sevennet-0-11Jul2024.pth", "float32", None),
        ("maceomat", "MACE-OMAT-0 medium", "mace", "calm-worker-mace", "mace-omat-0-medium.model", "float32", "default"),
        ("macepbe", "MACE-MATPES PBE", "mace", "calm-worker-mace", "MACE-matpes-pbe-omat-ft.model", "float32", "default"),
        ("macer2", "MACE-MATPES r2SCAN", "mace", "calm-worker-mace", "MACE-matpes-r2scan-omat-ft.model", "float32", "default"),
        ("mh1omat", "MACE-MH-1 (omat_pbe)", "mace", "calm-worker-mace", "mace-mh-1.model", "float32", "omat_pbe"),
        ("mh1r2", "MACE-MH-1 (matpes_r2scan)", "mace", "calm-worker-mace", "mace-mh-1.model", "float32", "matpes_r2scan"),
        ("mh1oc20", "MACE-MH-1 (oc20_usemppbe)", "mace", "calm-worker-mace", "mace-mh-1.model", "float32", "oc20_usemppbe"),
        ("macemp0", "MACE-MP-0 medium (2023)", "mace", "calm-worker-mace", "2023-12-03-mace-128-L1_epoch-199.model", "float32", "Default"),
    )
    return [{"key": key, "name": name, "family": family, "prefix": str(envs / prefix),
             "checkpoint": str(ckpt / model), "device": "cpu", "dtype": dtype, "head": head or ""}
            for key, name, family, prefix, model, dtype, head in models
            if (envs / prefix / "bin" / "python").exists() and (ckpt / model).exists()]


# GPU choices whose files have passed on the CPU but have not run on a GPU here yet.
CPU_ONLY_SO_FAR: set[str] = set()   # the last seven ran on 2026-12-25 and matched the CPU


def gpu_presets() -> list[dict]:
    """Models that passed CALM's worker checks here, on a GPU or the CPU, if installed."""
    envs = Path(os.environ.get("CALM_ENV_ROOT") or str(SITE / "envs"))
    ckpt = Path(os.environ.get("CALM_CHECKPOINT_ROOT") or str(SITE / "checkpoints"))
    out = []
    for key, name, family, prefix, model, dtype, head in (
        ("mace64", "MACE-MPA-0 medium, float64", "mace", "calm-worker-mace-rocm", "mace-mpa-0-medium.model", "float64", "default"),
        ("mace32", "MACE-MPA-0 medium, float32", "mace", "calm-worker-mace-rocm", "mace-mpa-0-medium.model", "float32", "default"),
        ("macemp0", "MACE-MP-0 medium (2023), float32", "mace", "calm-worker-mace-rocm",
         "2023-12-03-mace-128-L1_epoch-199.model", "float32", "Default"),
        # Academic Software License (non-commercial).
        ("maceomat", "MACE-OMAT-0 medium, float32", "mace", "calm-worker-mace-rocm",
         "mace-omat-0-medium.model", "float32", "default"),
        ("macepbe", "MACE-MATPES PBE, float32", "mace", "calm-worker-mace-rocm",
         "MACE-matpes-pbe-omat-ft.model", "float32", "default"),
        ("macer2", "MACE-MATPES r2SCAN, float32", "mace", "calm-worker-mace-rocm",
         "MACE-matpes-r2scan-omat-ft.model", "float32", "default"),
        ("mh1omat", "MACE-MH-1 (omat_pbe), float32", "mace", "calm-worker-mace-rocm",
         "mace-mh-1.model", "float32", "omat_pbe"),
        ("mh1r2", "MACE-MH-1 (matpes_r2scan), float32", "mace", "calm-worker-mace-rocm",
         "mace-mh-1.model", "float32", "matpes_r2scan"),
        ("mh1oc20", "MACE-MH-1 (oc20_usemppbe), float32", "mace", "calm-worker-mace-rocm",
         "mace-mh-1.model", "float32", "oc20_usemppbe"),
        ("chgnet", "CHGNet 0.3.0, float32", "chgnet", "calm-worker-chgnet-rocm", "chgnet-0.3.0.pth.tar", "float32", None),
        ("sevennet", "SevenNet-0, float32", "sevennet", "calm-worker-sevennet-rocm", "sevennet-0-11Jul2024.pth", "float32", None),
        ("allegro", "Allegro-OAM-L, float32", "nequip", "calm-worker-nequip-rocm", "allegro-oam-l-0.1-cuda-torch270rocm63.nequip.pth", "float32", None),
        ("orb", "Orb v3 conservative, float32", "orb", "calm-worker-orb-rocm",
         "orb-v3-conservative-inf-omat-20250404.ckpt", "float32", "orb_v3_conservative_inf_omat"),
        ("mattersim", "MatterSim 1M, float32", "mattersim", "calm-rocm", "mattersim-v1.0.0-1M.pth", "float32", None),
        ("mattersim5", "MatterSim 5M, float32", "mattersim", "calm-rocm", "mattersim-v1.0.0-5M.pth", "float32", None),
        ("matgl", "MatGL TensorNet r2SCAN, float32", "matgl", "calm-rocm",
         "matgl-TensorNet-PES-MatPES-r2SCAN-2025.2", "float32", None),
    ):
        if (envs / prefix / "bin" / "python").exists() and (ckpt / model).exists():
            body = {"family": family, "prefix": str(envs / prefix), "checkpoint": str(ckpt / model),
                    "device": "cuda", "dtype": dtype, "timeout": 1800}
            if head:
                body["head"] = head
            out.append({"key": key, "name": name, "potential": body, "gpu_tested": key not in CPU_ONLY_SO_FAR})
    return out


def gpu_builds() -> list[dict]:
    """GPU worker builds that can run a model of your own.

    CHGNet and SevenNet are left out: CALM accepts only published files for them.
    """
    envs = Path(os.environ.get("CALM_ENV_ROOT") or str(SITE / "envs"))
    builds = (("mace", "calm-worker-mace-rocm"), ("nequip", "calm-worker-nequip-rocm"),
              ("orb", "calm-worker-orb-rocm"), ("mattersim", "calm-rocm"), ("matgl", "calm-rocm"))
    return [{"family": family, "prefix": str(envs / prefix)} for family, prefix in builds
            if (envs / prefix / "bin" / "python").exists()]


def own_gpu_potential(body: dict) -> dict:
    build = next((b for b in gpu_builds() if b["family"] == body.get("own_family")), None)
    if build is None:
        raise ValueError("Choose one of the listed GPU builds")
    model = Path(str(body.get("own_model") or "")).expanduser()
    if not model.is_absolute() or not model.exists():
        raise ValueError(f"No such model file: {model}")
    if not str(model.resolve()).startswith(("/p/", "/usr/workspace/")):
        raise ValueError("Compute nodes need the model on a shared filesystem, under /p/ or /usr/workspace/")
    dtype = body.get("own_dtype") or "float32"
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype is float32 or float64")
    pot = {"family": build["family"], "prefix": build["prefix"], "checkpoint": str(model),
           "device": "cuda", "dtype": dtype, "timeout": 1800}
    head = model_head(build["family"], body.get("own_head"), model)
    if head:
        pot["head"] = head
    return {"key": "own", "name": f"{model.name[:48]} ({build['family']}), {dtype}", "potential": pot}


def flux(*args: str, timeout: float = 30) -> str:
    done = subprocess.run(["flux", *args], capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"flux {args[0]} failed: {(done.stderr or done.stdout).strip()[-400:]}")
    return done.stdout


JOB_ID = r"f[1-9A-HJ-NP-Za-km-z]{6,}"
LIST_LIMIT = 1000


def queue_jobs() -> dict[str, int]:
    """Nodes of each job this user has running or waiting in the queue, all projects.

    The header is asked for and checked, because an empty answer otherwise looks
    like an empty queue. Anything unreadable stops the submission.
    """
    out = flux("jobs", "-q", GPU_QUEUE, "--filter=pending,running",
               f"--count={LIST_LIMIT}", "-o", "{id.f58plain} {nnodes}")
    lines = [x.split() for x in out.replace("\u0192", "f").splitlines() if x.strip()]
    if not lines or lines[0] != ["JOBID", "NNODES"]:
        raise RuntimeError("Flux did not return a job list")
    jobs = {}
    for row in lines[1:]:
        if len(row) != 2 or not re.fullmatch(JOB_ID, row[0]) or not re.fullmatch(r"[1-9]\d{0,5}", row[1]):
            raise RuntimeError(f"Unreadable line in the Flux job list: {' '.join(row)[:60]!r}")
        jobs[row[0]] = int(row[1])
    if len(jobs) >= LIST_LIMIT:
        raise RuntimeError("Too many jobs to count")
    return jobs


def queue_nodes() -> int:
    return sum(queue_jobs().values())


@contextmanager
def submit_lock():
    """One submission at a time for this user, across consoles and login nodes."""
    user = getpass.getuser()
    shared = Path(f"/p/lustre5/{user}")
    path = Path(os.environ.get("CALM_GUI_LOCK")
                or (shared / ".calm-gpu-submit.lock" if shared.is_dir() else f"/tmp/{user}-calm-gpu-submit.lock"))
    with GPU_LOCK, open(path, "a") as fh:
        until = time.time() + 120
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > until:
                    raise RuntimeError("Another console of yours is submitting. Nothing was submitted.") from None
                time.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(to_json(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def make_plan(body: dict, potential: dict) -> list[dict]:
    """The chain as a list of ordinary actions; {"$": "a.b"} reads an earlier result."""
    formula = body.get("formula", "work_of_separation_unrelaxed_surfaces")
    relax = bool(body.get("relax", True))
    if formula == "work_of_adhesion_relaxed_surfaces" and (not relax or body.get("relax_cell")):
        raise ValueError("Work of adhesion needs the relaxation step, with the cell held fixed")
    pot = {"$": "pot.id"}
    steps: list[dict] = []

    def add(ident: str, title: str, action: str, args: dict, require: str | None = None):
        steps.append({"id": ident, "title": title, "action": action, "body": args, "require": require})

    add("pot", "Start the potential", "potential", potential)
    for side in ("a", "b"):
        add(f"opt_{side}", f"Optimise bulk {side.upper()}", "optimize",
            {"material_id": body[f"material_{side}"], "potential_id": pot,
             "fmax": float(body.get("bulk_fmax", 0.001)), "steps": int(body.get("bulk_steps", 500)),
             "optimizer": body.get("optimizer"), "relax_cell": bool(body.get("bulk_relax_cell", True))},
            "converged")
    for side in ("a", "b"):
        add(f"surf_{side}", f"Surfaces of {side.upper()}", "surfaces",
            {"material_id": {"$": f"opt_{side}.material.id"}, "miller": body[f"miller_{side}"],
             "layers": int(body.get("layers") or 4), "thickness": optional(body, "thickness"), "vacuum": float(body.get("vacuum") or 0),
             "cut_phase": optional(body, f"cut_{side}")})
    add("search", "Search", "search", {
        **{k: body[k] for k in ("max_principal_strain", "max_atoms", "max_supercell_index",
                                "max_candidates", "mismatch_weight", "cond_max", "symmetry_mode",
                                "symprec", "angle_tolerance", "metric_tolerance") if k in body},
        "surfaces_a": {"$": "surf_a.id"}, "surfaces_b": {"$": "surf_b.id"},
        "index_a": int(body.get("index_a", 0)), "index_b": int(body.get("index_b", 0))})
    place = int(body.get("candidate") or 0)
    if place < 0:
        raise ValueError("The candidate to build starts at 0")
    add("build", f"Build candidate {place}" if place else "Build the top candidate", "build", {
        "search_id": {"$": "search.id"}, "index": place, "gap": float(body.get("gap", 1.5)),
        "periodic_gap": optional(body, "periodic_gap"), "shift_a": body.get("shift_a"), "shift_b": body.get("shift_b"),
        "alpha": float(body.get("alpha", 0.5)), "strain_partition": body.get("strain_partition", "both")})
    current = {"$": "build.id"}
    refs = {k: body.get(k) for k in ("reference_vacuum", "surface_fmax", "surface_steps")}
    n = int(body.get("n_interfaces", 2))
    add("as_built", "Energy as built", "adhesion",
        {**refs, "interface_id": current, "potential_id": pot, "n_interfaces": n,
         "formula": "work_of_separation_unrelaxed_surfaces"})
    if body.get("partition", True):
        add("partition", "Strain partition", "partition",
            {"interface_id": current, "potential_id": pot, "points": int(body.get("points", 9)),
             "metric": body.get("metric") or None})
        current = {"$": "partition.interface.id"}
    if body.get("gapscan"):
        gap_list(body.get("gaps", ""))  # refuse a bad list before a node is asked for
        add("gapscan", "Gap scan", "gapscan",
            {"interface_id": current, "potential_id": pot, "gaps": body["gaps"],
             "periodic_gap": optional(body, "scan_periodic_gap"), "relax_each": bool(body.get("relax_each")),
             "fmax": float(body.get("fmax", 0.05)), "steps": int(body.get("relax_steps", 300))}, "best")
        current = {"$": "gapscan.interface.id"}
    if body.get("registry", True):
        add("registry", "Registry", "registry",
            {"interface_id": current, "potential_id": pot,
             "steps": int(body.get("registry_steps", 150)), "seed": body.get("seed", 1),
             "translation_step": body.get("translation_step")})
        current = {"$": "registry.interface.id"}
    if relax:
        add("relax", "Relax", "relax",
            {"interface_id": current, "potential_id": pot, "fmax": float(body.get("fmax", 0.05)),
             "steps": int(body.get("relax_steps", 200)), "relax_cell": bool(body.get("relax_cell"))},
            "converged")
        current = {"$": "relax.relaxed_interface_id"}
    add("final", "Final energy", "adhesion",
        {**refs, "interface_id": current, "potential_id": pot, "formula": formula, "n_interfaces": n})
    return steps


def resolve(value, results: dict):
    if isinstance(value, dict) and set(value) == {"$"}:
        step, *path = value["$"].split(".")
        found = results[step]
        for key in path:
            if not isinstance(found, dict) or key not in found:
                raise RuntimeError(f"step {step!r} gave no {'.'.join(path)}")
            found = found[key]
        return found
    return {k: resolve(v, results) for k, v in value.items()} if isinstance(value, dict) else value


def run_plan(run: Path) -> int:
    """What the batch job executes: every step in order, stopping at the first failure."""
    need_calm()
    steps = read_json(run / "request.json")["steps"]
    STORE.attach(run / "work", "work")
    progress = {"host": socket.gethostname(), "started": time.time(), "status": "running",
                **code_hashes(),
                "steps": [{"id": s["id"], "title": s["title"], "status": "waiting"} for s in steps],
                "ids": {}, "summary": {}}
    results: dict[str, dict] = {}
    for step, row in zip(steps, progress["steps"]):
        row["status"] = "running"
        write_json(run / "progress.json", progress)
        print(f"== {step['title']}", flush=True)
        t0 = time.perf_counter()
        try:
            out = ACTIONS[step["action"]](resolve(step["body"], results))
            if step["require"] and not out.get(step["require"]):
                raise RuntimeError(f"{step['title']}: {out['note']}" if out.get("note") else
                                   f"{step['title']}: not {step['require']} "
                                   f"({out.get('termination_reason') or 'step limit'})")
        except Exception as exc:
            traceback.print_exc()
            row.update(status="failed", elapsed=time.perf_counter() - t0)
            progress.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished=time.time())
            write_json(run / "progress.json", progress)
            return 1
        results[step["id"]] = out
        row.update(status="done", elapsed=time.perf_counter() - t0)
        print(f"   {row['elapsed']:.1f} s", flush=True)
        ids = progress["ids"]
        ids[step["id"]] = out.get("id")
        for key in ("material", "interface"):
            if isinstance(out.get(key), dict):
                ids[f"{step['id']}.{key}"] = out[key]["id"]
        if out.get("relaxed_interface_id"):
            ids["relax.interface"] = out["relaxed_interface_id"]
        if step["action"] == "adhesion":
            progress["summary"][step["id"]] = {
                k: out[k] for k in ("quantity", "value_eV_per_A2", "value_J_per_m2")}
        if step["action"] == "gapscan":
            progress["summary"][step["id"]] = {**out["best"], "at_edge": out["at_edge"]}
        if step["action"] == "optimize":
            progress["summary"][step["id"]] = {"a0": out["cell_before"][0], "a": out["cell_after"][0]}
    progress.update(status="done", finished=time.time())
    write_json(run / "progress.json", progress)
    return 0


def source_material(ident: str) -> str:
    """The crystal as loaded. Each run optimises that with its own potential."""
    meta = STORE.get(ident)["meta"]
    if meta.get("source_id"):
        return meta["source_id"]
    if meta.get("optimised_with"):
        raise ValueError(f"{meta['label']} was optimised before the console kept its source. Load the crystal again.")
    return ident


def prepare_run(body: dict, potential: dict, name: str) -> Path:
    c_ids = {k: source_material(body[k]) for k in ("material_a", "material_b")}
    steps = make_plan({**body, **c_ids}, potential)
    run = STORE.dir / "flux" / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    (run / "work").mkdir(parents=True)
    sub = Store()
    sub.attach(run / "work", "work")
    for ident in dict.fromkeys(c_ids.values()):
        item = STORE.get(ident)
        sub.adopt({k: v for k, v in item.items() if k != "obj"}, STORE.obj(ident))
    write_json(run / "request.json", {"name": name, "steps": steps})
    return run


def submit_command(run: Path, minutes: int) -> list[str]:
    # Only these variables travel. The scheduler stores the submission
    # environment, so anything secret in it would be kept with the job.
    return ["batch", "-N1", "-n1", "--exclusive", "-q", GPU_QUEUE, "-t", f"{minutes}m",
            f"--job-name=calm-{run.name}", f"--cwd={run}", f"--output={run / 'job.log'}",
            "--env=-*", "--env=PATH", "--env=USER", "--env=LANG",
            *(f"--env={k}={os.environ[k]}" for k in ("CALM_CHECKOUT", "CALM_PYTHON") if os.environ.get(k)),
            str(HERE / "gpu_job.sh"), str(HERE), str(run)]


def code_hashes() -> dict:
    files = {"server_sha256": Path(__file__)}
    if calm is not None:
        files["worker_sha256"] = Path(calm.__file__).parent / "calculators" / "_worker.py"
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}


def act_gpu_submit(body: dict) -> dict:
    need_calm()
    preset = own_gpu_potential(body) if body.get("preset") == "own" else \
        next((p for p in gpu_presets() if p["key"] == body.get("preset")), None)
    if preset is None:
        raise ValueError("Choose one of the listed GPU potentials")
    minutes = int(body.get("minutes", 30))
    if not 5 <= minutes <= 60:
        raise ValueError(f"{GPU_QUEUE} runs take 5 to 60 minutes")
    with submit_lock():
        used = queue_nodes()
        if used + 1 > GPU_NODE_CAP:
            raise RuntimeError(f"You already have {used} {GPU_QUEUE} nodes running or waiting; "
                               f"the limit is {GPU_NODE_CAP}. Nothing was submitted.")
        run = prepare_run(body, preset["potential"], preset["name"])
        info = {"name": preset["name"], "submitted": time.time(), "minutes": minutes,
                "job": None, "state": "SUBMITTING", **code_hashes()}
        write_json(run / "run.json", info)
        try:
            said = flux(*submit_command(run, minutes), timeout=60).replace("\u0192", "f").split()
            job = said[-1] if said else ""
            if not re.fullmatch(JOB_ID, job):
                raise RuntimeError(f"flux did not return a job id: {' '.join(said)[:120]!r}")
        except Exception as exc:
            info.update(state="NOT SUBMITTED", error=f"{type(exc).__name__}: {exc}")
            write_json(run / "run.json", info)
            raise
        info.update(job=job, state="SCHED")
        write_json(run / "run.json", info)
        # The job list can lag the submission. Keep the lock until the job
        # shows in it, so the next count cannot miss this one.
        for _ in range(20):
            try:
                if job in queue_jobs():
                    break
            except Exception:
                pass
            time.sleep(1)
    print(f"submitted {job}: 1 {GPU_QUEUE} node for up to {minutes} min "
          f"({used + 1} of {GPU_NODE_CAP} nodes now in use or waiting)")
    return {"run": run.name, "job": job}


def run_dir(name: str) -> Path:
    if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", name or ""):
        raise ValueError("Unknown run")
    path = STORE.dir / "flux" / name
    if not (path / "run.json").is_file():
        raise ValueError("Unknown run")
    return path


def run_contacts(run: Path, ids: dict) -> dict:
    """Contact check of a run's first and last structures, worked out once and kept.

    Both matter: a relaxation can leave ordinary distances and still have
    started from atoms on top of each other.
    """
    kept = run / "checks.json"
    if not kept.is_file():
        last = next((ids[k] for k in ("relax.interface", "registry.interface",
                                      "gapscan.interface", "partition.interface") if ids.get(k)), None)
        source = Store()
        source.attach(run / "work", "work")
        out = {}
        for name, ident in (("start", ids.get("build")), ("final", last)):
            if ident:
                iface = source.obj(ident)
                atoms = iface.atoms() if callable(iface.atoms) else iface.atoms
                out[name] = contact_check(atoms, iface.side_a_indices)
        write_json(kept, out)
    return read_json(kept)


def run_setup(run: Path) -> dict | None:
    """The choices that tell one run from another, read from what was submitted."""
    steps = {s["id"]: s["body"] for s in read_json(run / "request.json").get("steps", [])}
    try:
        return {"material_a": steps["opt_a"]["material_id"], "material_b": steps["opt_b"]["material_id"],
                "miller_a": steps["surf_a"]["miller"], "miller_b": steps["surf_b"]["miller"],
                "layers": steps["surf_a"]["layers"], "index_a": steps["search"]["index_a"],
                "index_b": steps["search"]["index_b"], "gap": steps["build"]["gap"],
                "periodic_gap": steps["build"].get("periodic_gap"), "thickness": steps["surf_a"].get("thickness"),
                "shift_a": steps["build"].get("shift_a"), "shift_b": steps["build"].get("shift_b"),
                "gaps": steps.get("gapscan", {}).get("gaps"),
                "candidate": steps["build"].get("index", 0),
                "cut_a": steps["surf_a"].get("cut_phase"), "cut_b": steps["surf_b"].get("cut_phase")}
    except KeyError:
        return None


def gpu_runs() -> list[dict]:
    """Every run in this workspace, newest first, with fresh scheduler state."""
    with GPU_LOCK:
        base = STORE.dir / "flux"
        found = sorted((p for p in base.iterdir() if (p / "run.json").is_file()),
                       reverse=True) if base.is_dir() else []
        infos = {p: read_json(p / "run.json") for p in found}
        for path, info in infos.items():
            # A submission that was cut off may still have reached Flux. Ask once, by the run's own job name.
            if info.get("job") or info.get("state") not in ("SUBMITTING", "NOT SUBMITTED") or info.get("looked"):
                continue
            try:
                said = flux("jobs", "-a", "-n", f"--name=calm-{path.name}", "-o", "{id.f58plain}|{status}").split()
            except Exception:
                continue
            job, _, state = (said[0] if said else "").replace("\u0192", "f").partition("|")
            if re.fullmatch(JOB_ID, job) and re.fullmatch(r"[A-Z]+", state):
                info.update(job=job, state=state)
                info.pop("error", None)
            elif info["state"] == "SUBMITTING":
                info.update(state="NOT SUBMITTED", error="The console stopped while submitting. Flux has no job for this run.")
            info["looked"] = True
            write_json(path / "run.json", info)
        live = {i["job"]: p for p, i in infos.items() if i.get("job") and i["state"] not in FLUX_ENDED}
        problem = None
        if live:
            try:
                seen = set()
                for line in flux("jobs", "-n", "-o", "{id.f58plain}|{status}", *live).splitlines():
                    job, _, state = line.strip().replace("\u0192", "f").partition("|")
                    seen.add(job)
                    if not re.fullmatch(r"[A-Z]+", state):
                        continue
                    if job in live and state and state != infos[live[job]]["state"]:
                        infos[live[job]]["state"] = state
                        write_json(live[job] / "run.json", infos[live[job]])
                for job, path in live.items():
                    # Flux answered but no longer knows the job: after three such answers, stop waiting for it.
                    info = infos[path]
                    missing = 0 if job in seen else info.get("missing", 0) + 1
                    if missing != info.get("missing", 0):
                        info["missing"] = missing
                        if missing >= 3:
                            info["state"] = "LOST"
                        write_json(path / "run.json", info)
            except Exception as exc:  # keep the last known state and say so
                problem = f"Could not ask Flux: {exc}"
        out = []
        for path, info in infos.items():
            progress = read_json(path / "progress.json")
            error = progress.get("error") or info.get("error") or problem
            ended = info["state"] in FLUX_ENDED
            if ended and progress.get("status") != "done" and not progress.get("error"):
                log = path / "job.log"
                tail = log.read_text(errors="replace")[-600:] if log.is_file() else "no output"
                error = f"The job ended ({info['state'].lower()}) before the chain finished. {tail}"
            contacts = None
            if ended and progress.get("ids"):
                try:
                    contacts = run_contacts(path, progress["ids"])
                except Exception as exc:
                    print(f"contact check failed for {path.name}: {type(exc).__name__}: {exc}")
            out.append({"run": path.name, **info, "ended": ended, "error": error, "contacts": contacts,
                        "setup": run_setup(path),
                        "finished_chain": progress.get("status") == "done",
                        "code_changed": any(info.get(k) and progress.get(k) and info[k] != progress[k]
                                            for k in ("server_sha256", "worker_sha256")),
                        **{k: progress.get(k) for k in ("steps", "summary", "host", "started", "finished")}})
        return out


def gpu_state() -> dict:
    while True:     # the name and the runs must come from the same workspace
        name, runs = STORE.name, gpu_runs()
        if name == STORE.name:
            break
    state = {"workspace": name, "presets": [{k: p.get(k) for k in ("key", "name", "gpu_tested")} for p in gpu_presets()],
             "builds": gpu_builds(), "queue": GPU_QUEUE, "cap": GPU_NODE_CAP, "nodes": None, "problem": None,
             "runs": [{**r, "name": right_name(str(r.get("name", "")))} for r in runs]}
    try:
        state["nodes"] = queue_nodes()
    except Exception as exc:
        state["problem"] = f"Flux is not answering on this machine: {exc}"
    return state


def act_gpu_cancel(body: dict) -> dict:
    info = read_json(run_dir(body["run"]) / "run.json")
    if not re.fullmatch(JOB_ID, str(info.get("job") or "")):
        raise ValueError("That run was never submitted")
    flux("cancel", info["job"])
    print(f"cancelled {info['job']}")
    return {"run": body["run"]}


def act_gpu_collect(body: dict) -> dict:
    """Bring a finished run's objects into this workspace. Safe to repeat."""
    path = run_dir(body["run"])
    row = next(r for r in gpu_runs() if r["run"] == path.name)
    if not row["ended"]:
        raise RuntimeError("That run has not ended yet")
    source = Store()
    source.attach(path / "work", "work")
    with STORE._lock:
        new = [i for i in source._items.values() if i["id"] not in STORE._items]
        by_scope: dict[str, list[dict]] = {}
        for item in new:
            item["meta"]["run"] = path.name
            if item["storage"] == "calm":
                by_scope.setdefault(item["scope"], []).append(item)
        for scope, items in by_scope.items():
            target = STORE.dir / scope
            if not target.exists():
                # A CALM project carries its calculator with it, so take it whole
                # rather than start the GPU worker here to make a new one.
                part = STORE.dir / f".{scope}.{uuid.uuid4().hex[:6]}.part"
                shutil.copytree(source.dir / scope, part)
                os.replace(part, target)
                continue
            with source._project(scope) as old, STORE._project(scope) as here:
                for item in items:
                    try:
                        here.save(old.load(item["id"]), name=item["id"])
                    except Exception as exc:
                        item.update(storage="none", note=f"{type(exc).__name__}: {exc}")
                        print(f"numbers only for {item['id']}: {item['note']}")
        for item in new:
            STORE.adopt(item)
    print(f"brought in {len(new)} items from {path.name}")
    return {"run": path.name, "ids": read_json(path / "progress.json").get("ids", {}),
            "added": len(new), "state": workspace_state()}



ACTIONS = {
    "material": act_material,
    "surfaces": act_surfaces,
    "search": act_search,
    "build": act_build,
    "potential": act_potential,
    "energy": act_energy,
    "adhesion": act_adhesion,
    "relax": act_relax,
    "structure": act_structure,
    "export": act_export,
    "optimize": act_optimize,
    "sweep": act_sweep,
    "sweep_pick": act_sweep_pick,
    "registry": act_registry,
    "partition": act_partition,
    "compare": act_compare,
    "plot": act_plot,
    "manifest": act_manifest,
    "workspace": act_workspace,
    "gpu_submit": act_gpu_submit,
    "gpu_cancel": act_gpu_cancel,
    "gpu_collect": act_gpu_collect,
    "thickness": act_thickness,
    "gapscan": act_gapscan,
    "check_exports": act_check_exports,
    "check_manifests": act_check_manifests,
    "reference_files": act_reference_files,
    "own_energies": act_own_energies,
    "mp_search": act_mp_search,
    "delete": act_delete,
    "delete_workspace": act_delete_workspace,
    "empty_bin": act_empty_bin,
    "trace": act_trace,
    "details": act_details,
    "single_point": act_single_point,
    "coverage": act_coverage,
    "molecule_check": act_molecule_check,
    "table": act_table,
    "rename": act_rename,
    "frames": act_frames,
    "batch": act_batch,
    "pool": act_pool,
}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
# A login node is shared, and a loopback port is reachable by everyone logged in
# to it. Every request therefore needs this per-launch token: once in the link,
# then as a cookie. Scripts may send it as X-Calm-Token.
TOKEN = secrets.token_urlsafe(24)
FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}")
MAX_UPLOAD = 4 * 1024**3


def token_ok(value: str | None) -> bool:
    return bool(value) and hmac.compare_digest(value.encode(), TOKEN.encode())


MAX_BODY = 32 << 20     # a pasted structure is the largest thing a request carries


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True


class Handler(BaseHTTPRequestHandler):
    server_version = "CALMConsole/1.0"
    timeout = 30    # seconds a silent connection may hold a thread

    def log_message(self, fmt, *args):  # quieter terminal
        if os.environ.get("CALM_GUI_VERBOSE"):
            line = re.sub(r"token=[^&\s\"']+", "token=***", fmt % args)
            sys.__stderr__.write(f"{self.address_string()} {line}\n")

    # -- plumbing ----------------------------------------------------------
    def _send(self, code: int, payload: dict | list, ctype="application/json"):
        body = to_json(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        if not 0 < length <= MAX_BODY:
            raise ValueError("That request is too large")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except RecursionError:
            raise ValueError("That request is nested too deeply") from None
        if not isinstance(body, dict):
            raise ValueError("The request must be a JSON object")
        return body

    # -- access ------------------------------------------------------------
    def _cookie_name(self) -> str:
        return f"calm_console_{self.server.server_address[1]}"

    def _authorized(self) -> bool:
        if token_ok(self.headers.get("X-Calm-Token")):
            return True
        for part in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == self._cookie_name() and token_ok(value):
                return True
        return False

    def _deny(self, page: bool) -> None:
        if not page:
            return self._send(401, {"error": "Access expired. Open the link from the latest launch."})
        self._send_bytes(401, b"<!doctype html><title>CALM Console</title>"
                              b"<p style='font:16px system-ui;margin:3rem'>This console needs its access "
                              b"link. It is in <code>.access-url</code> beside server.py, and changes "
                              b"each time the server starts.</p>", "text/html; charset=utf-8")

    def _login(self, url) -> bool:
        """Swap a token in the link for a cookie, and take it out of the address bar."""
        query = parse_qsl(url.query, keep_blank_values=True)
        if not token_ok(dict(query).get("token")):
            return False
        rest = urlencode([(k, v) for k, v in query if k != "token"])
        self.send_response(303)
        self.send_header("Location", "/" + (f"?{rest}" if rest else ""))
        self.send_header("Set-Cookie", f"{self._cookie_name()}={TOKEN}; Path=/; HttpOnly; SameSite=Strict")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    # -- routes ------------------------------------------------------------
    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        route = url.path
        if route == "/" and self._login(url):
            return None
        if not self._authorized():
            return self._deny(page=route in ("/", "/index.html"))
        try:
            if route in ("/", "/index.html"):
                return self._serve_static("index.html")
            if route.startswith("/static/"):
                return self._serve_static(route[len("/static/"):])
            if route == "/api/status":
                return self._send(200, discover_environment())
            if route == "/api/state":
                return self._send(200, workspace_state())
            if route == "/api/gpu":
                return self._send(200, gpu_state())
            if route.startswith("/api/download/"):
                return self._download(unquote(route[len("/api/download/"):]))
            if route.startswith("/api/job/"):
                jid = unquote(route[len("/api/job/"):])
                with JOBS_LOCK:
                    job = JOBS.get(jid)
                if job is None:
                    return self._send(404, {"error": f"no job {jid}"})
                return self._send(200, job.snapshot())
            return self._send(404, {"error": f"no route {route}"})
        except Exception as exc:
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}",
                                    "trace": traceback.format_exc(limit=6)})

    def do_POST(self):  # noqa: N802
        route = urlparse(self.path).path
        if not self._authorized():
            return self._deny(page=False)
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):
            return self._send(403, {"error": "cross-origin request refused"})
        try:
            if route.startswith("/api/upload/"):
                return self._upload(unquote(route[len("/api/upload/"):]))
            body = self._read_json()
            if not route.startswith("/api/action/"):
                return self._send(404, {"error": f"no route {route}"})
            name = route[len("/api/action/"):]
            fn = ACTIONS.get(name)
            if fn is None:
                return self._send(404, {"error": f"no action {name!r}"})
            page = body.pop("_ws", None)
            wait = body.pop("_sync", False)
            with OPEN_LOCK:
                if page is not None and page != STORE.name:
                    raise ValueError(f"This page is on workspace {str(page)[:48]!r} but the console is now on "
                                     f"{STORE.name!r}, changed from another tab. Reload the page.")
                job = start_job(name, lambda: (same_worker(body), fn(body))[1])
            if wait:
                job.over.wait()
                if job.raised is not None:
                    raise job.raised
                return self._send(200, {"result": job.result})
            return self._send(202, {"job": job.id})
        except ValueError as exc:   # a request this console cannot use, said plainly
            return self._send(400, {"error": f"{type(exc).__name__}: {exc}"[:2000]})
        except Exception as exc:
            return self._send(500, {"error": f"{type(exc).__name__}: {exc}",
                                    "trace": traceback.format_exc(limit=6)})

    def _download(self, name: str):
        """A file this console wrote to its exports folder, and nothing else."""
        path = EXPORTS / name
        if not FILE_NAME.fullmatch(name) or path.is_symlink() or not path.is_file():
            return self._send(404, {"error": "no such export"})
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as fh:
            shutil.copyfileobj(fh, self.wfile)

    def _upload(self, name: str):
        """A model file from the page. Written beside its final name, then moved into place."""
        size = int(self.headers.get("Content-Length") or 0)
        problem = None
        if not FILE_NAME.fullmatch(name) or name.endswith(".part"):
            problem = "Model file names use letters, digits, dot, - and _ (120 at most)"
        elif not 0 < size <= MAX_UPLOAD:
            problem = f"Model files can be up to {MAX_UPLOAD // 1024**3} GB"
        elif (MODELS / name).exists():
            problem = f"You already have a model called {name}. Rename this one."
        if problem:
            self.close_connection = True  # the body is not read
            return self._send(400, {"error": problem})
        MODELS.mkdir(parents=True, exist_ok=True)
        part = MODELS / f".{uuid.uuid4().hex}.part"
        digest, left = hashlib.sha256(), size
        try:
            with part.open("xb") as fh:
                while left:
                    block = self.rfile.read(min(left, 1 << 20))
                    if not block:
                        raise ConnectionError("the upload stopped early")
                    fh.write(block)
                    digest.update(block)
                    left -= len(block)
            os.link(part, MODELS / name)  # fails if the name was taken meanwhile
        except FileExistsError:
            return self._send(400, {"error": f"You already have a model called {name}"})
        finally:
            part.unlink(missing_ok=True)
        return self._send(200, {"path": str(MODELS / name), "name": name, "size": size, "sha256": digest.hexdigest()})

    def _serve_static(self, rel: str):
        target = (STATIC / rel).resolve()
        if not target.is_relative_to(STATIC.resolve()) or not target.is_file():
            return self._send(404, {"error": f"no file {rel}"})
        ctype, _ = mimetypes.guess_type(str(target))
        return self._send_bytes(200, target.read_bytes(), ctype or "application/octet-stream")


def main() -> int:
    if sys.argv[1:2] == ["--run-plan"] and len(sys.argv) == 3:
        os.umask(0o077)
        return run_plan(Path(sys.argv[2]).resolve())
    host = os.environ.get("CALM_GUI_HOST", "127.0.0.1")
    port = int(os.environ.get("CALM_GUI_PORT", "8787"))
    os.umask(0o077)
    try:
        httpd = Server((host, port), Handler)
    except OSError as exc:
        print(f"Cannot listen on {host}:{port}: {exc.strerror or exc}. "
              "Set CALM_GUI_PORT to a free port.")
        return 1
    link = f"http://127.0.0.1:{port}/?token={TOKEN}"
    access = HERE / ".access-url"
    if calm is not None:
        PROJECTS.mkdir(parents=True, exist_ok=True)
        # Two consoles writing one projects folder would drop each other's items.
        global _PROJECTS_LOCK
        _PROJECTS_LOCK = open(PROJECTS / ".lock", "a+")
        try:
            fcntl.flock(_PROJECTS_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _PROJECTS_LOCK.seek(0)
            print(f"Another console is using {PROJECTS} ({_PROJECTS_LOCK.read().strip() or 'owner unknown'}). "
                  "Stop it first, or set CALM_GUI_PROJECTS to another folder.")
            return 1    # the running console's link file is left as it is
        _PROJECTS_LOCK.seek(0)
        _PROJECTS_LOCK.truncate()
        _PROJECTS_LOCK.write(f"{socket.gethostname()} pid {os.getpid()}\n")
        _PROJECTS_LOCK.flush()
        last = PROJECTS / ".last"
        name = last.read_text(encoding="utf-8").strip() if last.is_file() else "default"
        try:
            STORE.open(name)
        except Exception as exc:    # one damaged workspace must not keep the console down
            print(f"Could not open workspace {name!r}: {type(exc).__name__}: {exc}")
            bad = PROJECTS / name / "index.json"
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name) and bad.is_file():
                kept = bad.with_name(f"index.json.damaged-{time.strftime('%Y%m%d-%H%M%S')}")
                shutil.copy2(bad, kept)
                print(f"Its index is kept as {kept}. Opening 'default' instead.")
            STORE.open("default" if name != "default" else f"default-{time.strftime('%Y%m%d-%H%M%S')}")
    access.unlink(missing_ok=True)   # only now: this console owns the projects folder
    with os.fdopen(os.open(access, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
        fh.write(link + "\n")
    env = discover_environment()
    bar = "=" * 68
    print(bar)
    print("  CALM Console")
    print(bar)
    print(f"  CALM        : {env['calm_version'] or 'NOT IMPORTABLE'}")
    print(f"  Checkout    : {env['checkout']}")
    print(f"  Python      : {env['python']}  ({env['executable']})")
    print(f"  Host        : {env['host']}")
    print(f"  Recipes     : {len(env['recipes'])} worker recipes")
    print(f"  Prefixes    : {len(env['prefixes'])} built")
    print(f"  Checkpoints : {len(env['checkpoints'])}")
    if env["calm_import_error"]:
        print("\n  CALM did not import:\n" + env["calm_import_error"])
    print(bar)
    print(f"  Workspace   : {STORE.dir}")
    print(f"  Serving on  : {host}:{port}")
    print(f"  From a laptop: ssh -N -L {port}:127.0.0.1:{port} {env['host']}")
    # The link is a credential: show it to a person, never write it to a log.
    print(f"  then open     {link if sys.stdout.isatty() else f'the link in {access}'}")
    print(bar, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
