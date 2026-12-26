# CALM Console

The CALM Console is a web page for running CALM without writing Python. A small
server, using only the Python standard library, runs on the machine that has
CALM; you open the page in your own browser. From it you load two crystals,
choose a potential, cut surfaces, search for matching cells, build and refine an
interface, and get its interfacial energy. Every step calls the CALM library
itself.

This page is for anyone who wants to use the console. The last section is for
people changing its code.

## What you need

- A CALM checkout, and a Python that can import it (`python -c "import calm"`).
  The console lives in `calm-gui/` inside the checkout and adds no packages.
- `bash`, and `ssh` if the console runs on another machine. Nothing is
  installed, built or downloaded.
- Optional: worker environments and model files for machine-learned potentials
  (see [ML potential workers](../sphinx-manual/source/workers.rst)), and the
  Flux scheduler for stage 08.

With only CALM installed the console is already usable: the `ase` family (EMT)
and the tutorial crystals need no worker environment and no model file.

## Start it

On the machine that has CALM (a workstation, or one login node of a cluster):

```bash
cd calm-gui
./start.sh          # runs in the background on port 8795
./start.sh stop     # stops it
```

`start.sh` prints the host, the port, the process id, the log file, the `ssh`
command for your laptop, and the access link. You should see something like:

```
host node12  port 8795  pid 41234  log /tmp/you-calm-gui/8795.log
from your laptop:  ssh -N -L 8795:127.0.0.1:8795 node12
then open:         http://127.0.0.1:8795/?token=...
```

- When the output is not a terminal, the link is not printed. Read it from
  `calm-gui/.access-url`.
- `CALM_GUI_PORT=9001 ./start.sh` uses another port.
- `./start.sh stop` must be run on the same machine and with the same
  `CALM_GUI_PORT` as the start. It prints `stopped <pid>` when it stopped
  something and nothing otherwise.
- `./run.sh` runs the server in the foreground instead (port 8787, Ctrl-C to
  stop). The link is printed there too.

## Open it from a laptop

1. Forward the port, using the host name `start.sh` printed:

   ```bash
   ssh -N -L 8795:127.0.0.1:8795 <host>
   ```

2. Open the link `start.sh` printed, `http://127.0.0.1:8795/?token=...`.

Use the host name that was printed, not a general login alias: an alias can
land on a different node, where nothing is listening. The forward must point at
`127.0.0.1` on the remote side, because the server listens on loopback only.

**The link is a password.** A loopback port on a shared login node can be
reached by everyone logged in to that node, so every request needs a token, and
the token changes each time the server starts. The link is saved in
`calm-gui/.access-url`, readable only by you. The first visit swaps the token
for a cookie and removes it from the address bar. A script can send the token
in an `X-Calm-Token` header instead.

## A first run, with nothing but CALM

This builds a Cu/Ni interface with EMT. It needs no worker environment, no
model file and no GPU.

1. Stage 01: source *Tutorial structure*, name `cu`, press *Load as side A*.
   Choose `ni` and press *Load as side B*.
2. Stage 02: family `ase`, press *Register potential*, then *Optimise A and B*.
3. Stage 03: leave the Miller indices as they are and press *Generate both
   sides*.
4. Stage 04: press *Search interfaces*. The top candidate is selected.
5. Stage 05: press *Build interface*. The viewer shows the cell.
6. Stage 06: press *Scan gaps*. The console tries several gaps and keeps the
   one with the lowest energy, here 2 Å. Without this step the interface keeps
   the starting gap of 1.5 Å, which is too close for this pair and gives a
   negative work of separation.
7. Stage 07: press *Derive interfacial energy*. You should see a work of
   separation of about 0.156 eV/Å² (2.50 J/m²).

The bar at the bottom of the page shows the output and elapsed time of each
step. The page opens in a light theme. The *Theme* button at the foot
of the left panel steps through light, dark and system, and the choice is
remembered in that browser.

## The nine stages

Work down the page. Each stage uses what the one before it made, and changing
something earlier clears everything that depended on it.

The page opens on *Home*: what CALM is in one line, and six things it can do,
each linking to its stage.

The panel on the left lists Home and the nine stages in three groups. Click one
to go to it, or rest the pointer on it to see what it holds now, such as the two
crystals, the number of candidates or the work of separation. Under *On this
page* are the parts of the stage you are reading, with a dot that follows you
down them, and how far down the whole page you are. *Hide panel* gives the page
the full width and *Show panel* brings it back; in a narrow window the panel
opens over the page instead.

| Stage | What you do | What you get |
|---|---|---|
| 01 Materials | Load two crystals, side A and side B: a tutorial structure (`cu`, `ni`, `lif`, `li2o`), a file on the machine running the console, pasted POSCAR or CIF text, or a Materials Project search. | Two materials. |
| 02 Potential | Choose the model that gives energies and forces, then optimise both crystals with it. `ase` (EMT) runs inside the server. Every other family runs as a worker: a separate Python process in that model's own Conda environment. | A registered potential and two optimised crystals. |
| 03 Surfaces | Give a Miller index for each side and click the termination each side contributes. Or sweep several faces of A against several of B (36 pairs at most). Check that a termination cuts no molecule. | One surface per side. |
| 04 Search | Search for cells that both surfaces can share. Candidates are ranked by strain and size; click a row, or a point on the chart, to choose what is built. Compare several saved searches. | A chosen candidate. |
| 05 Build | Share the strain between the sides, set the gap, build the periodic interface. Atoms are coloured by element, with a teal ring on side A and an amber ring on side B. | An interface. |
| 06 Refine | Scan the gap, slide one side over the other (registry search), scan how the strain is shared, relax, play the relaxation back. | A refined interface, saved as a new item. |
| 07 Energy | A single point, or a convention (work of separation, work of adhesion, interface excess). Also: energies from your own runs, a comparison of potentials, and several candidates in one go. | The interfacial energy. |
| 08 GPU | Send the whole chain, stages 02 to 07, to one GPU node as a batch job. | A run you can open into the workspace. |
| 09 Workspace | Open, create and delete workspaces; write and check manifests; draw figures; name, look at, export and delete items. | |

Three rules explain the order:

- The potential comes before the surfaces because CALM requires both crystals
  to be optimised with the calculator used for the registry search and the
  strain scan. Without the optimisation, those two will not run.
- CALM refuses an interfacial energy when the crystals were optimised with a
  different potential. To compare potentials on one fixed geometry, build the
  interface from crystals that were not optimised.
- The first evaluation with a worker is slow, because the worker has to start
  and load its model.

### Fields worth knowing

- **Gap, Second gap** (stage 05): a periodic cell holds two contacts, that is,
  two places where the crystals meet: one inside the cell and one across its
  boundary. *Gap* is the distance between the crystals at the first, *Second
  gap* at the other. Blank means the same as *Gap*.
- **Alpha, Strain partition** (stage 05): how the mismatch between the two
  crystals is shared. `a` or `b` puts all of it on one side; `both` shares it,
  in the proportion alpha.
- **Shift a, Shift b** (stage 05): slide one side over the other by this
  fraction of the cell before building.
- **Or thickness** (stage 03): give a slab thickness in Å instead of a number
  of layers. *Preview thickness* shows the layers it would give.
- **Interfaces in cell** (stage 07): 2 for a cell built here, because it holds
  two contacts.
- **Lattice: also optimise the cell** (stage 02, More settings): leave it on
  unless the lattice constant you loaded must be kept.
- **Surface symmetry and the tolerances** (stage 04, More settings): leave
  them blank. The grey text in each field is CALM's default.
- **Vacuum, Slab fmax, Slab max steps** (stage 07, More settings): settings for
  the two free slabs that the work of separation and adhesion are measured
  against.
- **Device, dtype** (stage 02): where the model runs (`cpu`, `mps` for an Apple
  GPU, `cuda` for an NVIDIA GPU or an AMD GPU under ROCm) and its floating-point
  precision. Each family accepts only some combinations; the workers page lists
  them.
- A number field left blank where a value is required, or outside its range,
  stops the action and names the field. A blank optional field means "use
  CALM's default".

- **Cut height A, B** (stage 03, More settings): cut the crystal at a chosen
  height, from 0 to 1 of the repeat along the normal, instead of listing every
  termination. CALM 2.0.1 or newer; the fields are hidden with an older one.
- **Terminations of A, B** (stage 03, orientation sweep): needed when a face has
  several terminations. Give one number per face, in the order of the faces.
- **Find the lowest** (stage 06, strain partition): the quantity the scan
  minimises. Interface excess energy is the default. The other two include the
  strain energy of the slabs. *Total energy* needs CALM 2.0.1.
- **Rank to build** (stage 08): which candidate of its own search a GPU run
  builds; 0 is the best.

### Looking at structures

Stage 05 shows the interface. *Look at side A* (stage 01), *Look at chosen
surface A* (stage 03), *Facts and export* (stage 05) and *Look at selected row*
(stage 09) open the same viewer for one crystal, surface or interface, with its
facts: symmetry, cell, density, thickness, strain and so on.

| To | Do this |
|---|---|
| rotate | drag, or arrow keys |
| move | Shift and drag, or Shift and arrow keys |
| zoom | scroll, or + and - |
| see it straight on | *Front*, *Side*, *Top* |
| see more of the interface | *2 x 2* or *3 x 3 cells* (display only) |
| keep the picture | *Save picture*: a PNG 2400 pixels wide |

The window also exports POSCAR, CIF or XYZ. A crystal can be exported as stored,
or as its conventional or primitive cell. POSCAR files are read back and
compared; CIF and XYZ files are written by ASE and are not. For a crystal,
*Energy and forces* evaluates the stored cell with the registered potential and
gives the energy, largest force, stress and pressure.

### Charts and figures

Every chart in the console has *Save as* links under it: SVG and PNG for the
picture, CSV for the numbers. Point at a chart, or focus it and use the arrow
keys, to read a value.

- **Search** (stage 04): size against strain. Filled points are on the Pareto
  front. The table below can be sorted, or cut down to the front.
- **Compare saved searches** (stage 04): puts the candidates of two or more
  searches on one Pareto front. CALM accepts only searches that kept every
  candidate they admitted.
- **Optimisation and relaxation** (stages 02 and 06): energy and largest force
  at every step. Tick *keep every step* before relaxing to play the relaxation
  back in the viewer.
- **Several candidates** (stage 07): builds up to 12 ranks of the current
  search, relaxes them if asked, and compares their interfacial energies. A
  candidate that fails keeps its error in the table and the others go on.
- **CALM's own figures** (stage 09): choose a row, then a figure. The list shows
  only figures that fit the row. SVG is shown on the page; *PNG for print* and
  *PDF for print* write a file.
- **CALM table (CSV)** (stage 09): every column CALM holds for a search,
  registry search or strain partition.

### Molecules

*Check the terminations* (stage 03) asks CALM whether the chosen terminations
cut a molecule or a group such as PS4. Name the bonds to keep, with the longest
length of each: `P-S 2.4, S-O 1.7`. "Not checked" means CALM could not follow the
group you named, and the reason is given; it does not mean that nothing is cut.

### Optimising the crystals

The bulk force limit (fmax) starts at 0.001 eV/Å. In one test on α- and β-MnO2
with MACE-MATPES PBE and SevenNet-0 on the CPU, a limit of 0.03 left lattice
constants up to 0.34 % from the converged cell; at 0.001 they were within
0.003 %, for about twice the steps.

- A crystal keeps the cell from the optimisation that made it. Changing fmax
  later does nothing until you optimise again.
- An optimisation can report "converged" after 0 steps. The crystal was already
  within the force limit, so its lattice constant is the one it was loaded
  with. The page says so.
- A float32 model can leave a crystal slightly off its starting symmetry. The
  console puts it back on that symmetry and optimises again with the same
  potential, and uses the result only if that takes 0 steps.

### Gaps

The gaps fix the height of the cell: CALM's registry search, relaxation and
cell relaxation never change it. So the gap has to be chosen, and the gap scan
does that.

The gap scan (stage 06, or a tick box on a GPU run) rebuilds one contact at
3 to 12 gaps and compares the total energies. The comparison is fair because
the atoms and the in-plane cell are the same in each. Of the gaps that
converged and have no atoms too close, the one with the lowest energy becomes
the current interface. The page says when that gap sits at the end of the
range, which means the range should be widened. With *Second gap* blank, both
contacts move together.

The scan is part of the console, not of CALM.

### Close-atom warning

Every structure shown, and the first and last structures of every GPU run, are
checked for atoms much closer than the same elements sit inside the two
crystals: below 0.75 of the usual spacing (`CONTACT_LIMIT` in `server.py`). A
warning then appears beside the structure, beside its energy and in the run
table. It does not block anything.

The check exists because oxygen atoms once paired up across an MnO2 contact in
runs that had converged normally. It looks at distances only: a structure that
passes can still be wrong.

## Saving and workspaces

Work is saved as it is made, in `projects/<name>/`. A workspace is one such
folder. Stage 09 opens, creates and deletes them; a name is at most 48 letters,
digits, `_` or `-`. You cannot switch workspace while a job is running.

- CALM ties a saved project to one calculator. A workspace therefore holds one
  CALM project per potential, one more for results that need no potential, and
  the console's own list, `index.json`.
- CALM cannot save potentials, surface sets or sweeps. The console saves the
  request that made them and rebuilds them when needed.
- A comparison of potentials, and a run of several candidates, keep numbers only.
  The interfaces made for the candidates are saved as items of their own.
- The steps kept for playback are in `trajectories/`, and go when the relaxation
  is deleted.
- A relaxed interface is saved as a new item, and the viewer follows it.

**Restarting the console** keeps your work and reopens the workspace you had
open. It changes three things: the access link (open the new one), the job log
at the bottom of the page (it starts empty), and the first use of each
potential (its worker starts again, so that step is slow once). GPU runs
already submitted are not affected. If a workspace's `index.json` cannot be
read, the console keeps a copy as `index.json.damaged-<time>` and opens
`default`.

**Names.** *Name it* gives an item a name of your own. The label CALM's records use
stays beside it.

**Exports.** *Export POSCAR* writes the structure to `exports/`. CALM refuses
to overwrite an export, so each file is named for the item, the time and four
random characters. Each export is read back and compared as it is written, and
can be downloaded from its link. *Check exported files* and *Check manifests*
repeat the comparison later.

**Deleting.** Deleting an item goes through CALM's own cleanup and is final;
CALM refuses while later work uses the item. Deleting a workspace, or the
folder of a GPU run, moves it to `projects/.deleted`. *Empty the bin* removes
that for good.

## Potentials and models

Stage 02 lists the worker environments and model files it finds:

- Worker environments: every folder containing `bin/python` in the first of
  these that exists: `$CALM_ENV_ROOT`, `$CALM_SITE_ROOT/envs`, `~/calm-envs`.
- Model files: the files in `$CALM_CHECKPOINT_ROOT` or
  `$CALM_SITE_ROOT/checkpoints`, and those in `calm-gui/models/`.

The folders are read each time the page loads, so reload it after adding one.

The list *Checked model, CPU* fills in every field for a model that passed
CALM's worker checks on the CPU. It shows a model only when the environment and
the file have the names in `cpu_ready()` in `server.py`: environments called
`calm-worker-<family>` (`calm-worker-<family>-rocm` for PET and NequIP) and the
published file names. With other names, choose
the family, the worker environment and the model file by hand.

PET, Nequix, UMA and GRACE run on the CPU only.

### Model licences

Check the licence of every model before you use it; the console does not.
MACE-MP-0 and MACE-MPA-0 are MIT. MACE-OMAT-0, MACE-MATPES and MACE-MH-1 are
under the Academic Software License: academic, non-commercial use only.

MACE-MH-1 holds several trained heads in one file, and the choices name the
head. Do not mix energies from different heads, or from PBE and r2SCAN models,
in one work of separation.

### Use your own model file

In stage 02, give the path of a file on the machine running the console, or
send one from the browser (*Send a model file*, 4 GB at most). A sent file goes
to `calm-gui/models/`. A file with a name already there is refused, not
replaced.

A model file can run code when it is loaded. Load only files you trust.

| Family | What to know |
|---|---|
| MACE | Leave the head blank for a single-head model; the console sends `default`. A multi-head model needs the head name. |
| Orb | Put the architecture in the head field, for example `orb_v3_conservative_inf_omat`. |
| SevenNet-Omni | Put the training set in the head field, for example `mpa` or `matpes_r2scan`. |
| NequIP, Allegro | The model must be compiled for the device it runs on. |
| CHGNet, SevenNet | CALM accepts only the published files, by hash: CHGNet 0.3.0, and SevenNet-0, l3i5, Omni and Omni-i12. These two cannot take a model of your own. |

In stage 08 an own model needs a path and one of the GPU worker builds: MACE,
NequIP/Allegro, Orb, MatterSim or MatGL. The file must be on a filesystem the
compute nodes can read (see GPU runs). This route was checked on a GPU node
with MACE-MPA-0 medium given as an own model.

### Use energies from your own calculations

CALM accepts outside reference energies only from the calculator that gave the
interface energy, so totals from a DFT code cannot pass through it. The panel
*Your own energies* in stage 07 does the arithmetic instead:

1. Press *Write the structures*. The console writes the interface and its two
   free slabs.
2. Compute the three total energies with your own code.
3. Enter them, say where they came from, and press *Work out the energy*.

The result is (E_A + E_B − E_interface) / 2A, where A is the area of the cell
in the plane of the interface and the 2 counts its two contacts. The formula
was checked with EMT against CALM's own unrelaxed work of separation. The
result is saved as numbers only, with the source you typed.

### Materials Project

```bash
export MP_API_KEY=...      # in your own shell, not in a file here
./start.sh
```

The search is in stage 01. The key is taken out of the environment when the
console starts, so no worker or batch job inherits it, and it is sent only to
`api.materialsproject.org`.

Tested with a real key on 2026-12-25: searches by formula and by id, and
importing five crystals. Materials Project now answers with ids made of letters
(`mp-149` comes back as `mp-aaaaaaft`); both forms work in the search.

If the site says a certificate cannot be verified, your network re-signs HTTPS
traffic. `run.sh` uses the system's certificate list when it finds one. Set
`SSL_CERT_FILE` to use another.

## GPU runs

Stage 08 is written for the LLNL cluster it was developed on: the Flux
scheduler, a queue called `pdebug` with a 60-minute limit, AMD GPUs (worker
environments named `calm-worker-<family>-rocm`), and shared filesystems under
`/p/` and `/usr/workspace/`. On another machine the rest of the console works
unchanged. Stage 08 then needs four edits in `server.py`: `GPU_QUEUE`,
`GPU_NODE_CAP`, the environment names in `gpu_presets()` and `gpu_builds()`,
and the path test in `own_gpu_potential()`.

To submit a run:

1. Load both crystals (stage 01) and set the fields in stages 02 to 07 as you
   want the run to use them.
2. In stage 08 choose the potential and a time limit of 5 to 60 minutes, and
   tick the steps to include.
3. Press *Submit to one node*. The run appears in the table with its state.
4. When it has finished, press *Open results*. Its items are copied into the
   workspace; pressing it again is safe.

The job takes one whole node. It runs the chain with one potential: optimise
both crystals as loaded, surfaces, search, build, energy as built, strain
partition, registry search, relax, final energy. The first step that fails ends
the run, and the steps before it are kept.

The run builds the best candidate of its own search, not the row you
clicked in stage 04. *Rank to build* asks for another rank. Cut heights set in
stage 03 are used.

Limits and records:

- Before submitting, the console counts your nodes in the queue, running and
  waiting, over all your projects, and refuses to pass 8 (`GPU_NODE_CAP`). The
  count is made under a lock shared by all your consoles (`CALM_GUI_LOCK`). If
  the job list cannot be read, the submission is refused.
- The potentials offered are those in `gpu_presets()` whose worker environment
  and model file are present. All 16 have finished a full chain on a GPU here;
  the last seven, all MACE, on 2026-12-25. A choice added to `CPU_ONLY_SO_FAR`
  is marked on the page as not yet run on a GPU.
- The job works in `projects/<name>/flux/<run>/work`, a separate workspace, so
  the page stays usable while it runs.
- `request.json` holds the steps, `progress.json` what happened, `job.log` the
  output.
- The job receives only `PATH`, `USER` and `LANG` from the server's
  environment, plus `CALM_CHECKOUT` and `CALM_PYTHON` when they are set.
- The job reads `server.py` and `run.sh` when it starts, not when it is
  submitted. `run.json` records the hashes of `server.py` and CALM's worker at
  submission, `progress.json` those of the code that ran, and the page says so
  if they differ.

Stage 09 lists each run as one line that opens to show the items it brought in.

## Settings

All are environment variables, read when the console starts.

| Variable | Default | Meaning |
|---|---|---|
| `CALM_GUI_PORT` | 8795 with `start.sh`, 8787 with `run.sh` | Port to listen on. |
| `CALM_GUI_HOST` | `127.0.0.1` | Address to listen on. Leave it alone on a shared machine: anything else exposes the console beyond that machine. |
| `CALM_CHECKOUT` | the folder above `calm-gui` | The CALM source tree, the folder that holds `calm/`. |
| `CALM_PYTHON` | `python3`, then `python` | An interpreter that can import CALM. |
| `CALM_SITE_ROOT` | `/p/lustre5/$USER/CALM` (the cluster it was developed on; set it on yours) | Folder holding `envs/` (worker environments) and `checkpoints/` (model files). |
| `CALM_ENV_ROOT` | `$CALM_SITE_ROOT/envs`, then `~/calm-envs` | Worker environments alone. |
| `CALM_CHECKPOINT_ROOT` | `$CALM_SITE_ROOT/checkpoints` | Model files alone. |
| `CALM_GUI_PROJECTS` | `calm-gui/projects` | Saved workspaces. |
| `CALM_GUI_EXPORTS` | `calm-gui/exports` | Structures and manifests written from the page. |
| `CALM_GUI_MODELS` | `calm-gui/models` | Model files sent from the browser. |
| `CALM_GUI_CACHE` | `/tmp/$USER-calm-gui` | Caches, temporary files, and `start.sh`'s log and process id file. Keep it on a disk local to the machine. |
| `CALM_GUI_LOCK` | `/p/lustre5/$USER/.calm-gpu-submit.lock` if that folder exists, otherwise `/tmp/$USER-calm-gpu-submit.lock` | Lock file that makes GPU submissions from all your consoles take turns. Put it on a filesystem every login node shares. |
| `CALM_GUI_VERBOSE` | unset | Set it to log every request. The token is masked. |
| `OMP_NUM_THREADS` | 8 | Threads for CPU models, kept low so a console does not take a whole shared login node. |
| `MP_API_KEY` | unset | Materials Project key; see Materials Project. |

`run.sh` also sets `SPGLIB_OLD_ERROR_HANDLING=False` and `PYTHONNOUSERSITE=1`,
and points `TMPDIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, `HF_HOME` and
`MPLCONFIGDIR` into `CALM_GUI_CACHE`, replacing any value you had set.

## Troubleshooting

**The browser cannot connect.** Check that the `ssh -L` command is still
running and names the host `start.sh` printed. Then check the server: its log
is `/tmp/$USER-calm-gui/<port>.log` on that host. `/tmp` belongs to one
machine, so the log, the process id file and `./start.sh stop` work only where
you started the console.

**"This console needs its access link" or "Access expired. Open the link from
the latest launch."** The token changes at every start. Open the new link:
`cat calm-gui/.access-url` on the machine running the console.

**"Cannot listen on 127.0.0.1:8795: Address already in use."** Another program,
a console started with `run.sh`, or another user's console has the port.
`start.sh` stops only a console it started itself on the same port. Choose
another: `CALM_GUI_PORT=8801 ./start.sh`.

**"Another console is using .../projects (host pid N)."** Two consoles must not
write one projects folder. The message names the host and process id of the
first. Stop that one (`./start.sh stop` on that host), or give the second its
own folder: `CALM_GUI_PROJECTS=/path/to/other ./start.sh`. The first console
and its link are not affected.

**"error: no CALM checkout found."** `run.sh` looks for a folder containing
`calm/__init__.py`: the parent of `calm-gui` first, then the current directory.
If `calm-gui` was moved out of the CALM repository, set `CALM_CHECKOUT`.

**"error: no interpreter could import calm."** Activate the environment CALM is
installed in before starting, or set `CALM_PYTHON=/path/to/env/bin/python`.

**A model environment or model file is not listed in stage 02.** See Potentials
and models for where the console looks. The folders are read when the page
loads, so reload it after changing them.

**"no answer after 60 s."** The server did not write its link within a minute,
usually because importing CALM from a slow filesystem took longer. Read the
log, or run `./run.sh` in the foreground to see the start-up output.

**A credential you exported is missing in a worker.** At start the server
removes every environment variable whose name contains TOKEN, SECRET, PASSWORD,
PASSWD, CREDENTIAL, API_KEY, APIKEY or ACCESS_KEY, so that no worker or batch
job inherits it. A model that needs such a variable to download must be
downloaded beforehand.

**A field or option described here is not on the page.** The console hides what the
CALM it runs on lacks. The version is at the top of the page: cut heights and the
*total energy* scan need 2.0.1.

## Security notes

- The console listens on loopback, and every request needs the token of the
  current launch. Anyone who has the link can run code as you. Do not paste it
  into chat or email.
- Do not set `CALM_GUI_HOST` to anything but `127.0.0.1` on a shared machine.
- A model file can run code when it is loaded. Load only files you trust.
- Variables that look like credentials are removed from the server's
  environment at start.
- The Materials Project key is sent only to `api.materialsproject.org` and is
  never written to disk or shown.
- Everything the console writes is readable by you alone.
- Requests from other web pages are refused, and a request body is limited to
  32 MB.

## For developers

### Layout

```
server.py          HTTP server, saved-item store and job runner; standard library only
static/index.html  the whole page in one file; no CDN and no build step
run.sh             foreground launcher; finds CALM and sets its environment
start.sh           background launcher; prints the access link
gpu_job.sh         batch script for one GPU run
projects/          saved workspaces, one folder each; projects/.deleted is the bin
exports/           structures and manifests written from the page
models/            model files sent from the browser
.access-url        the current access link
```

The last four are created at run time and are ignored by git. There are no
third-party Python packages beyond CALM's own, and no npm. The page uses Inter
and a monospace face if the system has them and falls back if not, so it works
with no network.

Every action that changes something runs as a background job with its output
captured. The server keeps the logs of the 200 most recent finished jobs, in
memory.

### Themes

The page opens light, and follows the operating system's setting only when the
theme is set to *system*. The choice is kept in `localStorage` and applied before first paint, so a reload
into dark never flashes white.

Every colour the page paints with is a CSS custom property, declared twice:
once in `:root` (light) and once in `html.dark`. That includes the colours the
two canvases use. A canvas inherits no CSS, so the structure viewer and the
Home animation call `palette()`, which reads the properties at draw time. The viewer
is repainted when the theme changes, because pixels already drawn do not
restyle themselves.

If you add a colour anywhere, add it to both blocks. A value hardcoded in a
rule or a canvas call will not switch, and the symptom is one stray colour, not
an error.

### The opening animation

Two lattices drift in from opposite sides and lock into a shared cell. The
spacings are schematic. When the page opens, the animation fills the window.
Once the box is drawn, the upper atoms in it turn a little and come back while
the lower ones slide by one atom. The picture then shrinks into its place on
*Home* as the rest of the page appears. A click, a key or a scroll skips it. In
a background tab it waits until the tab is seen. A reload part-way down the page
does not replay it. Clicking the CALM Console name in the header goes to Home
and plays it again.

Choosing *Home* in the panel plays it again in place. Under
`prefers-reduced-motion` only the finished cell is drawn.

### Rehearse a GPU chain without a node

In a Python started with the environment `run.sh` sets:

```python
import server
server.STORE.open("rehearsal")      # a workspace that holds the two crystals
run = server.prepare_run(body, potential, "name")
```

Do this while no console is using the same projects folder. `body` holds the
fields the page sends for a GPU run and `potential` is a CPU potential. Then
run `./gpu_job.sh <console dir> <run dir>`. The page itself only prepares GPU
runs.
