ML potential workers
====================

**Check a local worker**
   Run the doctor before sending structures to a separate model environment. :ref:`Doctor and benchmark <sec-workers-run-the-doctor-and-benchmark>`.

**Compare calculator evidence**
   Record the effective model and worker configuration with the calculation. :doc:`ASE calculators and potentials <calculators>`.

.. _sec-workers-purpose:

Purpose
-------

A worker is a separate Python process that CALM starts from a model's own Conda prefix. CALM sends it structures and reads back energy, forces and stress, so the model's packages never enter the CALM environment.

Read this page if you want to use a machine-learned interatomic potential (MLIP) through ``calm.Potential.isolated`` on macOS arm64, on Linux x86-64 or on an AMD GPU. :ref:`Families and platforms <sec-workers-families-and-platforms>` lists what runs where, and :ref:`Terms <sec-workers-terms>` defines the words this page uses. The macOS commands start at :ref:`Install and run the first calculation <sec-workers-install-and-run-the-first-calculation>`. The Linux and AMD GPU commands start at :ref:`Create and check a worker on Linux <sec-workers-create-and-check-a-worker-on-linux>`.

Run CALM in one Python session and keep each MLIP in its own local Conda prefix. Start with **CHGNet on CPU**. The pinned package contains the checkpoint, and on the Apple M1 Max used for the macOS tests the four-atom test took less time on CPU than on MPS. Use your own system size to choose a device.

A local web interface that drives these workers is in ``calm-gui/`` in the repository; see its README.

.. _sec-workers-families-and-platforms:

Families and platforms
----------------------

Choose the family first, then the recipe for your platform. ``calm.Potential.isolated`` accepts twelve family names. The table lists the eleven that load a checkpoint, with the devices and dtypes that registration accepts for each and the recipe files in ``environments/workers/``. The twelfth, ``ase``, runs ASE's EMT from the host environment's own prefix on ``cpu`` with ``float64``; it takes no checkpoint and needs no recipe.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - Devices accepted
     - dtypes accepted
     - macOS arm64 recipe
     - Linux x86-64 CPU recipe
     - AMD GPU (ROCm) recipe
   * - ``chgnet``
     - ``cpu``, ``mps``, ``cuda``
     - float32
     - ``chgnet-osx-arm64.yml``
     - ``chgnet-linux-x86_64.yml``
     - ``chgnet-linux-x86_64-rocm.yml``
   * - ``mace``
     - ``cpu``, ``mps``, ``cuda``
     - float32 or float64; float32 only on ``mps``
     - ``mace-osx-arm64.yml``
     - ``mace-linux-x86_64.yml``
     - ``mace-linux-x86_64-rocm.yml``
   * - ``sevennet``
     - ``cpu``, ``mps``, ``cuda``
     - float32
     - ``sevennet-osx-arm64.yml``
     - ``sevennet-linux-x86_64.yml``
     - ``sevennet-linux-x86_64-rocm.yml``
   * - ``nequip`` (NequIP and Allegro)
     - ``cpu``, ``cuda``
     - float32 or float64, equal to the dtype of the compiled model
     - ``nequip-osx-arm64.yml``
     - none
     - ``nequip-linux-x86_64-rocm.yml``
   * - ``grace``
     - ``cpu``
     - float64
     - ``grace-osx-arm64.yml``
     - ``grace-linux-x86_64.yml``
     - none; CPU only
   * - ``uma``
     - ``cpu``
     - float32
     - ``uma-osx-arm64.yml``
     - none
     - none; CPU only
   * - ``mattersim``
     - ``cpu``, ``cuda``
     - float32 or float64
     - none
     - ``mattersim-linux-x86_64.yml``
     - none
   * - ``orb``
     - ``cpu``, ``cuda``
     - float32
     - none
     - ``orb-linux-x86_64.yml``
     - none
   * - ``matgl``
     - ``cpu``, ``cuda``
     - float32
     - none
     - ``matgl-linux-x86_64.yml``
     - none
   * - ``pet``
     - ``cpu``
     - float32 or float64
     - none
     - none; use the ROCm recipe on the CPU
     - ``pet-linux-x86_64-rocm.yml``, for CPU use only
   * - ``nequix``
     - ``cpu``
     - float32
     - none
     - ``nequix-linux-x86_64.yml``
     - none; CPU only

Read the table with these points in mind:

* ``cuda`` is the device name for an NVIDIA GPU and also for an AMD GPU under ROCm, because a PyTorch built for ROCm presents the AMD GPU through its ``torch.cuda`` interface. ``mps`` is the Apple GPU. Every GPU run recorded on this page used an AMD GPU; no NVIDIA run is recorded.
* The device and dtype columns state what registration accepts. The tables further down state which combinations were run.
* ``dtype`` defaults to ``float64`` in ``calm.Potential.isolated`` and in the doctor. Pass ``dtype="float32"`` (``--dtype float32``) for the float32-only families ``chgnet``, ``sevennet``, ``uma``, ``orb``, ``matgl`` and ``nequix``, and for a ``nequip`` model compiled at float32; registration refuses them otherwise.
* PET's only recipe is ``pet-linux-x86_64-rocm.yml``, although PET runs on the CPU only. The prefix carries a ROCm build of PyTorch, and registration refuses ``cuda`` for this family.
* MatterSim, Orb and MatGL have no ROCm recipe in the tree. Their GPU rows were run in prefixes with package versions that differ from the pinned CPU recipes; :ref:`MatterSim, Orb and MatGL <sec-workers-mattersim-orb-and-matgl>` gives the versions and what that means for the comparison.
* UMA and NequIP have no Linux CPU recipe. UMA has a macOS recipe only, and NequIP's one Linux recipe is the ROCm one.

.. _sec-workers-checkpoint-and-head-rules:

Checkpoint and head rules
^^^^^^^^^^^^^^^^^^^^^^^^^

Give each family the kind of checkpoint and the head it requires; registration refuses anything else before a worker starts.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - Checkpoint
     - Head
   * - ``chgnet``
     - The CHGNet 0.3.0 file packaged with ``chgnet``. CALM identifies it by digest and refuses any other file.
     - none
   * - ``mace``
     - A local model file.
     - The head name stored in the checkpoint; see the MACE rule below.
   * - ``sevennet``
     - One of four published files, identified by digest: SevenNet-0 11Jul2024, SevenNet-l3i5, SevenNet-Omni or SevenNet-Omni-i12.
     - None for SevenNet-0 and SevenNet-l3i5. A training-set name for the two Omni files.
   * - ``nequip``
     - A TorchScript file whose name ends in ``.nequip.pth``, compiled for the device you request.
     - none
   * - ``grace``
     - A TensorFlow SavedModel directory that contains ``saved_model.pb`` and no symlinks.
     - none
   * - ``uma``
     - A local FAIRChem inference file.
     - none
   * - ``mattersim``
     - A single checkpoint file.
     - none
   * - ``orb``
     - A single checkpoint file.
     - The architecture, a name that begins with ``orb_``, for example ``orb_v3_conservative_inf_omat``.
   * - ``matgl``
     - A model directory without symlinks.
     - none
   * - ``pet``
     - A file that keeps its published name, of the form ``pet-<model>-<size>-v<x.y.z>.ckpt``, for example ``pet-mad-s-v2.0.0.ckpt``. A renamed file is refused, because ``upet`` reads the model, size and version from the name.
     - none
   * - ``nequix``
     - A file whose name ends in ``.nqx``.
     - none

**MACE head.** Pass the head name that the checkpoint stores. The worker compares the name you pass with the names in the checkpoint exactly, including case, and CALM sends ``Default`` when you pass no head. Leave the head out for MACE-MP-0a small and MACE-MP-0 medium, which name their head ``Default``. Pass ``head="default"`` (``--head default`` to the doctor) for MACE-MPA-0 medium, which names its only head ``default``. For any other MACE checkpoint, find the name first: with the wrong name the worker stops with ``Requested MACE head unavailable`` and reports the head it got.

**SevenNet head.** Pass no head for SevenNet-0 and SevenNet-l3i5. For SevenNet-Omni and SevenNet-Omni-i12, pass one of the thirteen training-set names: ``mpa``, ``omat24``, ``matpes_pbe``, ``matpes_r2scan``, ``mp_r2scan``, ``oc20``, ``oc22``, ``odac23``, ``omol25_low``, ``omol25_high``, ``spice``, ``qcml`` or ``pet_mad``.

**NequIP and Allegro dtype.** Pass the dtype that the compiled model records as ``model_dtype``. Registration reads it from the ``.nequip.pth`` file and refuses a different value. It also refuses a file whose type names are not unique element symbols.

.. _sec-workers-inputs-a-worker-refuses:

Inputs a worker refuses
^^^^^^^^^^^^^^^^^^^^^^^

Check your structure against this list before a long run. The host environment tests every structure before sending it, and a refusal raises an error instead of returning a number.

* Atomic numbers below 1 are refused: ``Atomic numbers must be 1 or more``.
* Positions or cell vectors that are not finite are refused: ``Positions and cell must be finite``.
* A stress request needs a full-rank cell, that is, three linearly independent cell vectors: ``stress requires a full-rank cell``. This applies to every family except ``ase``.
* Nequix needs all three directions periodic or none. A cell periodic in one or two directions is refused: ``Nequix requires full periodicity or none``.
* CHGNet needs all three directions periodic.
* UMA needs all three directions periodic, a cell of nonzero volume, and charge and spin unset or zero.
* Nonzero initial charges or initial magnetic moments are refused for every family.

.. _sec-workers-terms:

Terms
-----

* **Worker:** a separate Python process, started from a model's own Conda prefix, that computes energy, forces and stress for CALM.
* **Worker family:** the name passed as ``family`` that selects one model framework to run as a worker, for example ``mace`` or ``orb``.
* **Prefix:** the directory of one Conda environment, the one that contains ``bin/python``.
* **Recipe:** a Conda environment file in ``environments/workers/``, named ``<family>-<platform>.yml``, that pins the packages of one worker family on one platform.
* **Host environment:** the Python environment in which CALM itself is installed and from which it starts workers.
* **Checkpoint:** the trained model that a worker loads, either a single file or, for GRACE and MatGL, a directory.
* **Digest:** the SHA-256 of a checkpoint file, or one SHA-256 over the relative path and contents of every file in a checkpoint directory, by which CALM identifies the model.
* **Head:** an extra name that some families need to select one model inside a checkpoint: the output head for MACE, the training set for SevenNet-Omni and the architecture for Orb.
* **Device:** where the model runs: ``cpu``, ``mps`` (the Apple GPU) or ``cuda`` (an NVIDIA GPU, or an AMD GPU under ROCm).
* **ROCm:** AMD's GPU software stack; a PyTorch built for ROCm presents an AMD GPU under the device name ``cuda``.
* **dtype:** the floating-point precision of the model, ``float32`` or ``float64``.
* **The doctor:** the command ``python -m engineering.qualification.mlip_doctor``, which checks one worker against a reference calculation and exits with status 0 only if every check passes.
* **Reference calculation:** the same checkpoint evaluated directly through the framework's own ASE calculator inside the worker's prefix, without CALM's worker in between; the doctor compares the worker with it.
* **Test cell:** the structure the doctor evaluates, a four-atom Cu₃Ni cell that is sheared and has one atom displaced so that forces and stress are not zero.
* **Adapter hash:** the SHA-256 of ``calm/calculators/_worker.py``, the script that runs inside the worker, recorded with every result as ``adapter_sha256``.
* **Cold time and warm median:** cold time runs from registration to the end of the first energy and force evaluation and includes process start and model loading; warm median is the median time of five further evaluations on the same worker.

.. _sec-workers-what-ran:

What ran
--------

This section opens the macOS half of the page, which runs to the end of :ref:`Experimental FAIRChem UMA worker <sec-workers-experimental-fairchem-uma-worker>`. In that half, supported means that the named checkpoint passed the CALM tests below on an Apple M1 Max with 32 GiB, native arm64 macOS 27.3. Each passing case produced periodic energy and forces matching direct ASE, nonzero stress checked by finite differences, and converged fixed-cell Cu/Ni adhesion references. These checks establish interoperability on this test cell. Assess accuracy separately for your chemistry. The Linux x86-64 and AMD GPU half, with its own machines and versions, starts at :ref:`Linux x86-64 worker families <sec-workers-linux-x86-64-worker-families>`.

The six trained models were tested with the worker in revision ``394ebdd``. Adding FAIRChem changed the shared worker hash. Use the original revision for exact replay and rerun the doctor before making new comparisons.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Checkpoint and task
     - Worker package
     - CPU
     - Apple MPS
     - Weight source and terms
   * - MACE-MP-0a small, ``Default`` head
     - ``mace-torch==0.3.17``
     - float64
     - float32
     - `ACEsuit <https://github.com/ACEsuit/mace-foundations>`__, public MIT model and `MIT code <https://github.com/ACEsuit/mace>`__
   * - GRACE-1L-OMAT, ``segment_sum`` SavedModel
     - ``tensorpotential==0.6.2.2``
     - float64
     - Unsupported here
     - `Public inference weights <https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models>`__, :ref:`academic non-commercial terms <sec-workers-grace>` for code and weights
   * - CHGNet 0.3.0 MPtrj, ``efsm``
     - ``chgnet==0.4.2``
     - float32
     - float32
     - Packaged, `modified BSD terms <https://github.com/CederGroupHub/chgnet/blob/main/LICENSE>`__
   * - SevenNet-0, 11 July 2024, single fidelity
     - ``sevenn==0.13.0``
     - float32
     - float32
     - `Packaged checkpoint <https://sevennet.readthedocs.io/en/latest/user_guide/pretrained.html>`__, `MIT code <https://github.com/MDIL-SNU/SevenNet>`__
   * - `NequIP-OAM-S 0.1 <https://www.nequip.net/models/mir-group/NequIP-OAM-S%3A0.1>`__, ASE TorchScript
     - ``nequip==0.19.2``
     - float32 model
     - Unsupported here
     - Public CC BY 4.0 weights, `MIT code <https://github.com/mir-group/nequip>`__
   * - `Allegro-OAM-L 0.1 <https://www.nequip.net/models/mir-group/Allegro-OAM-L%3A0.1>`__, ASE TorchScript
     - Same stack with ``nequip-allegro==0.8.3``
     - float32 model
     - Unsupported here
     - Public CC BY 4.0 weights, `MIT code <https://github.com/mir-group/allegro>`__

No authentication was needed for these six checkpoints. The :ref:`experimental FAIRChem UMA worker <sec-workers-experimental-fairchem-uma-worker>` has a separate offline test with random weights. CALM distributes no weights. Retain attribution and review the terms of any artifact before redistribution. For `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__ artifacts, credit the authors, link the license and indicate modifications when sharing. The packaged CHGNet and SevenNet tests use the files in their official wheels. We did not establish separate redistribution rights for those weights. Other checkpoints, heads, library versions and hardware remain unverified.

.. _sec-workers-install-and-run-the-first-calculation:

Install and run the first calculation
-------------------------------------

These commands are for macOS arm64; on Linux x86-64 follow :ref:`Create and check a worker on Linux <sec-workers-create-and-check-a-worker-on-linux>` instead. From the root of a checkout containing ``Potential.isolated``, use a native arm64 Conda installation and new prefix paths. The recipes use conda-forge and pip packages from PyPI. You can also activate your existing CALM environment and skip the host creation and installation steps. Keep the host active while creating workers. For a different model, stop after the host import check and choose a :ref:`tested worker <sec-workers-other-tested-workers>`.

.. code-block:: bash

   export ROOT="$HOME/calm-mlip"
   export PIP_INDEX_URL=https://pypi.org/simple
   mkdir -p "$ROOT"
   conda env create --platform osx-arm64 -p "$ROOT/host" -f environments/calm.yml
   conda activate "$ROOT/host"
   python -m pip install -e . --no-deps
   python -c 'import platform, calm; print(platform.machine(), calm.__file__)'

   conda env create --platform osx-arm64 -p "$ROOT/chgnet" -f environments/workers/chgnet-osx-arm64.yml
   "$ROOT/chgnet/bin/python" -m pip check
   export CHG="$ROOT/chgnet/lib/python3.11/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"

Use the directory containing ``bin/python`` as ``prefix``. Find an existing prefix with ``conda env list``. CALM runs its interpreter directly, without activating it or installing CALM there.

.. code-block:: python

   import os
   from pathlib import Path
   import calm

   root = Path(os.environ["ROOT"])
   potential = calm.Potential.isolated(
       "chgnet", prefix=root / "chgnet", checkpoint=os.environ["CHG"],
       device="cpu", dtype="float32",
   )
   cu = calm.Material.from_ase(calm.tutorial_structure("cu"))
   result = cu.single_point(potential=potential, properties=("energy", "forces", "stress"))
   print(result["properties"]["energy"], result["units"])
   print(result["calculator"]["spec"])

For a model-free check, use ``calm.Potential.isolated("ase", prefix=sys.prefix)`` after importing ``sys`` in the host. Ordinary ``calm.Potential("ase", "EMT")`` runs in-process. Experts can still supply a live ASE instance with ``calculator=`` instead of ``potential=``.

.. _sec-workers-run-the-doctor-and-benchmark:

Run the doctor and benchmark
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The checkout provides a small benchmark and an independent direct ASE invocation in the selected prefix. Run CPU first. Request MPS explicitly in a separate run.

.. code-block:: bash

   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ENABLE_MPS_FALLBACK=0
   python -m engineering.qualification.mlip_doctor chgnet --prefix "$ROOT/chgnet" --checkpoint "$CHG" --dtype float32 --stress --adhesion
   python -m engineering.qualification.mlip_doctor chgnet --prefix "$ROOT/chgnet" --checkpoint "$CHG" --dtype float32 --device mps --stress --adhesion

The doctor prints the resolved spec, maximum stress disagreement, total energy, largest force component, timings and adhesion in eV/Å². Omit ``--adhesion`` for a shorter check. ``--stress`` tests all six ASE components against centered cell derivatives at fixed fractional coordinates. The displacement gradients are 0.001 for float32 and 0.00001 for float64. Absolute stress limits of 0.0003 and 0.000001 eV/Å³ respectively allow for energy subtraction at each precision. Direct energy and force agreement limits are 0.00002 for float32 and 1e-9 for float64, in eV and eV/Å. A failed check stops the command. The packaged models use their official names for the direct cross-check.

For a four-atom sheared Cu₃Ni cell, cold time includes registration, hashing, process startup, model loading and the first energy and force call. Warm time is the median of five further evaluations with the ASE cache cleared on the same worker. The first few iterations can include compilation. The command reports each sample. Disk and OS caches may already be warm. Repeat in fresh processes before making speed comparisons. These are single-run observations. MACE uses different precisions across devices.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Model
     - CPU cold (s)
     - CPU warm (ms)
     - MPS cold (s)
     - MPS warm (ms)
   * - CHGNet
     - 1.59
     - 26.3
     - 2.04
     - 84.5
   * - MACE
     - 4.06
     - 32.8
     - 3.17
     - 54.5
   * - GRACE
     - 8.22
     - 7.1
     - —
     - —
   * - SevenNet
     - 3.81
     - 39.7
     - 4.42
     - 99.7
   * - NequIP
     - 3.34
     - 5.4
     - —
     - —
   * - Allegro
     - 4.34
     - 751.0
     - —
     - —

.. _sec-workers-other-tested-workers:

Other tested workers
--------------------

These are the macOS arm64 commands for the other families tested on the Apple M1 Max. Install only the ones you need. Store checkpoints outside the checkout. Download explicitly while online and check the digest before loading. Use a trusted interpreter and trusted artifacts. Model loaders can execute code. The subprocess separates dependencies and provides no security sandbox.

.. _sec-workers-mace:

MACE
^^^^

.. code-block:: bash

   conda env create --platform osx-arm64 -p "$ROOT/mace" -f environments/workers/mace-osx-arm64.yml
   export MACE="$ROOT/small.model"
   curl -fL 'https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model' -o "$MACE"
   echo "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  $MACE" | shasum -a 256 -c - &&
   python -m engineering.qualification.mlip_doctor mace --prefix "$ROOT/mace" --checkpoint "$MACE" --stress --adhesion

Use ``family="mace"``. This checkpoint names its head ``Default``, which CALM sends when you pass no head; :ref:`Checkpoint and head rules <sec-workers-checkpoint-and-head-rules>` says when to pass another name. Append ``--device mps --dtype float32`` for the MPS doctor. On MPS, the worker casts the published double-precision weights on CPU before transfer. Inference runs on the requested device. The upstream PyTorch loader warns about full model deserialization. A named host loader such as ``Potential.mace()`` can use an upstream download path. For offline work use ``Potential.isolated`` with the exact local file.

.. _sec-workers-sevennet:

SevenNet
^^^^^^^^

.. code-block:: bash

   conda env create --platform osx-arm64 -p "$ROOT/sevennet" -f environments/workers/sevennet-osx-arm64.yml
   export SEVEN="$ROOT/sevennet/lib/python3.11/site-packages/sevenn/pretrained_potentials/SevenNet_0__11Jul2024/checkpoint_sevennet_0.pth"
   python -m engineering.qualification.mlip_doctor sevennet --prefix "$ROOT/sevennet" --checkpoint "$SEVEN" --dtype float32 --stress --adhesion

Use ``family="sevennet"`` with float32 and optionally ``--device mps``. The standard `ASE backend <https://sevennet.readthedocs.io/en/latest/user_guide/ase_calculator.html>`__ warns that optional tensor product acceleration is off. No D3, CUDA extensions or native LAMMPS were tested. CHGNet warns when PyTorch converts its volume tensor to a scalar. Both models passed the independent stress check on this test cell.

.. _sec-workers-nequip-and-allegro:

NequIP and Allegro
^^^^^^^^^^^^^^^^^^

The two models share a `NequIP ASE loader <https://nequip.readthedocs.io/en/latest/integrations/ase.html>`__. Select **one** `Zenodo package <https://zenodo.org/records/18775904>`__ and compile on the target machine. To use Allegro, set ``MODEL=Allegro-OAM-L-0.1`` instead. The download sizes are 5.6 MB and 80.7 MB respectively. Keep the original package, compiler versions and compiled file.

.. code-block:: bash

   conda env create --platform osx-arm64 -p "$ROOT/nequip" -f environments/workers/nequip-osx-arm64.yml
   MODEL=NequIP-OAM-S-0.1
   case "$MODEL" in
     NequIP-OAM-S-0.1) SHA=63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa ;;
     Allegro-OAM-L-0.1) SHA=3f0d3ca7bb136d4c2ee76278170fcbe756436f037e16c673a86e2c57d271c64e ;;
   esac
   curl -fL "https://zenodo.org/records/18775904/files/$MODEL.nequip.zip" -o "$ROOT/$MODEL.nequip.zip"
   echo "$SHA  $ROOT/$MODEL.nequip.zip" | shasum -a 256 -c - &&
   "$ROOT/nequip/bin/nequip-compile" "$ROOT/$MODEL.nequip.zip" "$ROOT/$MODEL.nequip.pth" --mode torchscript --device cpu --target ase &&
   python -m engineering.qualification.mlip_doctor nequip --prefix "$ROOT/nequip" --checkpoint "$ROOT/$MODEL.nequip.pth" --dtype float32 --stress --adhesion

Use ``family="nequip"`` with the compiled file in each case. CALM checks the embedded model precision and requires unique element symbols as type names. A different compiled digest creates a distinct identity, including when recompilation changes artifact bytes. This CPU route excludes CUDA-specific compiler options.

.. _sec-workers-grace:

GRACE
^^^^^

**Check eligibility before installing or downloading.** CALM's MIT license covers CALM. The `Academic Software Licence (ASL) <https://github.com/ICAMS/grace-tensorpotential/blob/master/LICENSE.md>`__ governs TensorPotential and the `GRACE weights <https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models>`__. Section 13 covers academic non-commercial research at qualifying institutions, including governmental institutions, and excludes fee-based services and commercial product or service development. Check the specific work with your institution. The model repository treats download or use as agreement. CALM bundles neither TensorPotential nor its weights.

For eligible users, the commands below fetch the pinned 26.8 MB inference archive. Use a fresh model directory. For offline use, point ``GRACE_DIR`` at an existing trusted, self-contained directory containing ``saved_model.pb``, variables and metadata, then run only the doctor command with your existing prefix.

.. code-block:: bash

   conda env create --platform osx-arm64 -p "$ROOT/grace" -f environments/workers/grace-osx-arm64.yml
   "$ROOT/grace/bin/python" -m pip check
   export GRACE_DIR="$ROOT/GRACE-1L-OMAT"
   archive="$ROOT/GRACE-1L-OMAT-model.tar.gz"
   curl -fL 'https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve/9b5fcdf4c84c3e9aae637697aea52c35a4654041/models/GRACE-1L-OMAT-model.tar.gz' -o "$archive" &&
   echo "cc72ebdfd18e9a5c58da4b6ce654b3ccb14074779a296e6419312e5b9f168a13  $archive" | shasum -a 256 -c - &&
   test ! -e "$GRACE_DIR" && tar -xzf "$archive" -C "$ROOT" &&
   python -m engineering.qualification.mlip_doctor grace --prefix "$ROOT/grace" --checkpoint "$GRACE_DIR" --stress --adhesion

Supply the extracted directory as ``checkpoint``. CALM hashes the files and relative paths inside that directory, so the recorded model digest differs from the archive checksum. Keep the directory free of symlinks and extra files.

.. code-block:: python

   import os
   from pathlib import Path
   import calm

   grace = calm.Potential.isolated(
       "grace", prefix=Path(os.environ["ROOT"]) / "grace",
       checkpoint=os.environ["GRACE_DIR"], device="cpu", dtype="float64",
   )
   cu = calm.Material.from_ase(calm.tutorial_structure("cu"))
   result = cu.single_point(potential=grace, properties=("energy", "forces", "stress"))
   print(result["properties"]["energy"], result["units"])

The worker uses TensorFlow 2.20.0 with tf-keras 2.20.1 and disables GPU visibility. TensorFlow Metal is unsupported here. The doctor checks the nonzero stress against all six energy derivatives. The worker also checks for actual model predictions because TensorPotential can substitute zeros for missing outputs. TensorFlow logged a type promotion warning on this Mac, including during direct ASE evaluation. The numerical checks passed. First use can take longer than the timing above while caches are built.

.. _sec-workers-experimental-fairchem-uma-worker:

Experimental FAIRChem UMA worker
--------------------------------

**CPU only, float32.** The native arm64 installation and offline CALM integration passed with a small, randomly initialized FAIRChem network. Trained UMA performance, memory use, stress and adhesion remain unverified. The worker rejects MPS. No CUDA or UMA Nitro acceleration is used.

For Cu/Ni the first candidate is `UMA-S-1.2.1 <https://facebookresearch.github.io/fairchem/uma/>`__ with the ``omat`` task for inorganic materials. Spin polarization effects are included in that training target, but you cannot select the magnetic state. Use fully periodic cells of nonzero volume and leave charge and spin unset or zero. The worker accepts no head override. It uses `single_point inference <https://facebookresearch.github.io/fairchem/ase-calculator/>`__, one worker and seed 41. It returns raw energies without external isolated-atom or formation-energy tables.

.. _sec-workers-install-and-check-without-model-access:

Install and check without model access
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep the host active and set ``ROOT`` as in :ref:`the first calculation <sec-workers-install-and-run-the-first-calculation>`. Skip the first line if the worker is already installed. FAIRChem needs a writable cache even when offline. The test generates a new file and refuses to overwrite it.

.. code-block:: bash

   conda env create --platform osx-arm64 -p "$ROOT/uma" -f environments/workers/uma-osx-arm64.yml
   export FAIRCHEM_CACHE_DIR="$ROOT/fairchem-cache"
   "$ROOT/uma/bin/python" -m pip check
   "$ROOT/uma/bin/python" -B -m engineering.qualification.mlip_uma_fixture "$ROOT/untrained.pt"
   python -m engineering.qualification.mlip_doctor uma --prefix "$ROOT/uma" --checkpoint "$ROOT/untrained.pt" --dtype float32 --stress --untrained

This checks direct ASE, the persistent calculator and ``Material.single_point`` on the same sheared cell. The doctor also checks all six stress derivatives. Use the generated file only for testing. The ``--untrained`` option suppresses prediction and timing output and excludes ``--adhesion``.

.. _sec-workers-use-a-trained-checkpoint:

Use a trained checkpoint
^^^^^^^^^^^^^^^^^^^^^^^^

The `FAIRChem library <https://github.com/facebookresearch/fairchem>`__ is MIT-licensed. The `UMA model repository and FAIR Chemistry terms <https://huggingface.co/facebook/UMA>`__ require separate access and sharing account information with the provider. Review authority to accept for your institution, attribution, redistribution and acceptable use, including restrictions concerning military, nuclear and ITAR-related applications. Noncommercial or open-source status alone does not establish eligibility.

After approval, obtain ``checkpoints/uma-s-1p2p1.pt`` through the model repository. Keep the trusted file outside CALM. Record the source revision and verify its SHA-256 against the selected artifact before loading. Set ``UMA`` to that local path. A model name alone is insufficient. The worker uses a path-only loader with Hugging Face offline mode enabled. A checkpoint can execute code.

.. code-block:: bash

   export UMA="$ROOT/uma-s-1p2p1.pt"
   shasum -a 256 "$UMA"
   python -m engineering.qualification.mlip_doctor uma --prefix "$ROOT/uma" --checkpoint "$UMA" --dtype float32 --stress --adhesion

.. code-block:: python

   import os
   from pathlib import Path
   import calm

   uma = calm.Potential.isolated(
       "uma", prefix=Path(os.environ["ROOT"]) / "uma",
       checkpoint=os.environ["UMA"], device="cpu", dtype="float32",
   )
   cu = calm.Material.from_ase(calm.tutorial_structure("cu"))
   result = cu.single_point(potential=uma, properties=("energy", "forces", "stress"))
   print(result["properties"]["energy"], result["units"])

Use the same ``uma`` throughout the bulk, interface and separated-surface calculations. Check every relaxation for convergence. A successful test with random parameters cannot establish whether a trained checkpoint is suitable for a particular interface.

.. _sec-workers-reuse-a-calculation-safely:

Reuse a calculation safely
--------------------------

* The host passes atom order, atomic numbers, positions in Å, ASE cell rows, periodic flags and tags. It applies constraints once. Other metadata stays on the host. Nonzero initial charges and magnetic moments are rejected. CHGNet requires full periodicity.
* Registration probes the prefix and hashes the checkpoint. ``potential.validate()`` checks construction. Test actual structures and requested properties separately. Use ``timeout=240`` for a longer per-exchange deadline in seconds. The default is 120. Missing stress or failed inference raises an error. Never infer variable-cell reliability from an advertised property or a single structure.
* For a host versus worker comparison, fix the starting geometry. Registry search derives its effective seed from the requested seed and the calculation inputs, including calculator identity. Even host and isolated EMT can sample different shifts. Record the selected translation and rebuild it for each potential before comparing relaxation or adhesion.
* Use **one potential** for optimized bulks, interface relaxation, raw energy and both independently relaxed surfaces. For work of adhesion check convergence, fixed cells, composition, vacuum and the number of contacts. The doctor uses two periodic contacts and 10 Å of vacuum padding on each isolated face. Its numerical result is a workflow check.
* Each scoped CALM operation owns a worker. To keep one model loaded across repeated standalone calls, use ``with contextlib.closing(potential.calculator()) as calc:`` after importing ``contextlib``, then pass ``calculator=calc``. Switching models means constructing another calculator. Close the first to release memory.
* After restarting Python, register the same model again before computing. Saved evidence contains the checkpoint digest, adapter hash, runtime versions, device, dtype and task settings. The local paths stay in memory. Names and paths alone cannot establish identity. Preserve the original worker recipe, ``pip freeze`` output, compiled model, working CALM revision and full result spec. A changed adapter, environment or model can require a separate study.
* For :doc:`snapshot projects <projects>`, pass the potential at creation. A saved standalone result can lack the execution record needed for full manifest verification. Use ``project.calculate(interface)`` to record a managed calculation. Worker-backed requests recompute even with ``reuse=True``. A recovered project declaration cannot launch an interpreter until you register it locally.
* The worker sets PyTorch MPS fallback off. CPU preprocessing and data transfer can still occur. For unavailable devices, request CPU explicitly and keep the results separate. A missing package requires fixing that prefix. No worker installs packages or fetches weights during evaluation.

.. _sec-workers-linux-x86-64-worker-families:

Linux x86-64 worker families
----------------------------

Use this half of the page to run a worker on Linux x86-64, on the CPU or on an AMD GPU. The rules in :ref:`Families and platforms <sec-workers-families-and-platforms>` and :ref:`Reuse a calculation safely <sec-workers-reuse-a-calculation-safely>` apply unchanged. What differs from macOS is the recipe file, the checksum command and where ``HOME`` and the caches should live. Each subsection below names its recipes, gives its commands and then lists the recorded runs with the machine and versions that are known for them.

.. _sec-workers-create-and-check-a-worker-on-linux:

Create and check a worker on Linux
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Work from the root of the CALM checkout with the host environment active. Create the host environment as in :ref:`Install and run the first calculation <sec-workers-install-and-run-the-first-calculation>`, leaving out ``--platform osx-arm64``. The doctor is part of the source checkout and is not installed with the package, so it runs only from the checkout root.

**1. Create the prefix from a named recipe.** CHGNet is the example because its checkpoint is inside the package, so nothing has to be downloaded. For another family, take the recipe name from :ref:`Families and platforms <sec-workers-families-and-platforms>`.

.. code-block:: bash

   export ROOT=/path/to/calm-mlip   # on a cluster, a project or scratch directory, not your home directory
   mkdir -p "$ROOT"
   conda env create -p "$ROOT/chgnet" -f environments/workers/chgnet-linux-x86_64.yml            # CPU
   conda env create -p "$ROOT/chgnet-rocm" -f environments/workers/chgnet-linux-x86_64-rocm.yml  # AMD GPU
   "$ROOT/chgnet/bin/python" -m pip check
   export CHG="$ROOT/chgnet/lib/python3.11/site-packages/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"

One copy of the checkpoint serves both prefixes, because CALM identifies it by digest and not by path.

**2. Put HOME and the caches on the node's own disk.** Do this in the shell that will run the doctor or your Python session, after the prefixes exist.

.. code-block:: bash

   export CALM_TMP="/tmp/$USER-calm"
   mkdir -p "$CALM_TMP/home" "$CALM_TMP/cache"
   export HOME="$CALM_TMP/home" XDG_CACHE_HOME="$CALM_TMP/cache"
   export TORCH_HOME="$CALM_TMP/torch" HF_HOME="$CALM_TMP/hf"

Two things go wrong otherwise. A full home directory stops the import: MatGL creates its cache under ``Path.home()`` when it is imported and MatterSim uses ``~/.local/mattersim/pretrained_models``, neither reads a cache variable, so with the home quota used up ``import matgl`` fails before any model is read. A parallel filesystem makes the import slow: with ``HOME`` and ``XDG_CACHE_HOME`` on Lustre one ``import mattersim`` took 412.8 s and every default deadline expired, and with both on node-local storage it took 15.5 s (single measurements; the machine and date are not recorded). Every worker start pays that cost again. ``TORCH_HOME`` and ``HF_HOME`` are the cache variables that PyTorch and the Hugging Face libraries read; they were not part of that measurement.

**3. Run the doctor.** Run the CPU prefix first, then the ROCm prefix with ``--device cuda``.

.. code-block:: bash

   python -m engineering.qualification.mlip_doctor chgnet --prefix "$ROOT/chgnet" --checkpoint "$CHG" --dtype float32 --stress --adhesion
   python -m engineering.qualification.mlip_doctor chgnet --prefix "$ROOT/chgnet-rocm" --checkpoint "$CHG" --dtype float32 --device cuda --stress --adhesion

* ``--device`` defaults to ``cpu``. Pass ``--device cuda`` for an AMD GPU under ROCm.
* ``--dtype`` defaults to ``float64``. Pass ``--dtype float32`` for the float32-only families.
* ``--head`` passes the head, for the families that need one.
* ``--timeout`` is the number of seconds allowed for each exchange with the worker and for the reference calculation. The default is 120 s. Raise it when a prefix imports slowly, for example ``--timeout 900`` (an example value, not a tested one): a slow import is not a failed one.
* ``--stress`` adds the stress check and ``--adhesion`` the adhesion workflow. Omit ``--adhesion`` for a shorter check.

A pass prints, in this order: the registered spec as one line of JSON; with ``--stress``, a line ``max stress error (eV/A^3)`` followed by the value; one line of JSON with the keys ``energy_eV``, ``max_force_component_eV_A``, ``cold_s``, ``warm_median_s`` and ``warm_s``; and with ``--adhesion``, a line ``adhesion (eV/A^2)`` followed by the value. The doctor prints no summary word. A pass is exit status 0, which ``echo $?`` shows as ``0``; a failed check stops the command with a Python error and a nonzero status. The doctor's output spells Å as a plain A and marks the exponent with a caret; this page writes the same units as eV/Å³ and eV/Å².

**4. Check downloaded files with sha256sum.** On Linux, ``sha256sum "$FILE"`` prints the SHA-256 of a file and ``echo "<digest>  $FILE" | sha256sum -c -`` checks it. The macOS commands on this page use ``shasum -a 256`` and ``shasum -a 256 -c -`` for the same two jobs. This page gives no download address for the checkpoints used only in the Linux runs (MatterSim, Orb, MatGL, PET, Nequix, SevenNet-l3i5, SevenNet-Omni, SevenNet-Omni-i12, MACE-MP-0 medium and MACE-MPA-0 medium), and a full digest only for the SevenNet files. Obtain each from its publisher, review its terms, and keep the SHA-256 of the file you use with your results.

**5. Use the worker from Python.** Register it with ``calm.Potential.isolated`` and pass the result as ``potential``.

.. code-block:: python

   import os
   from pathlib import Path

   import calm

   root = Path(os.environ["ROOT"])
   potential = calm.Potential.isolated(
       "chgnet",
       prefix=root / "chgnet-rocm",
       checkpoint=os.environ["CHG"],
       device="cuda",
       dtype="float32",
       timeout=240,
   )
   cu = calm.Material.from_ase(calm.tutorial_structure("cu"))
   result = cu.single_point(potential=potential, properties=("energy", "forces", "stress"))
   print(result["properties"]["energy"], result["units"])
   print(result["calculator"]["spec"])

The full call is ``calm.Potential.isolated(family, *, prefix, checkpoint=None, device="cpu", dtype="float64", head=None, timeout=120.0)``. Because ``dtype`` defaults to ``float64``, the float32-only families must pass ``dtype="float32"``. Use ``device="cpu"`` with the CPU prefix. Add ``head=`` for the families that need one, for example ``head="orb_v3_conservative_inf_omat"`` for Orb or ``head="default"`` for MACE-MPA-0 medium. ``timeout`` is in seconds and applies to each exchange with the worker.

.. _sec-workers-how-to-read-the-result-tables:

How to read the result tables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every row below is one doctor run on the test cell. *Max stress error* is the largest absolute difference, over the six stress components, between the stress the worker returns and a centred finite difference of its energy under a symmetric strain of 1e-3 at float32 or 1e-5 at float64; the run passes only if every component agrees within 3e-4 eV/Å³ at float32 or 1e-6 eV/Å³ at float64. *Energy* is the total energy of the test cell in eV and *Max force* is its largest force component in eV/Å; the worker must agree with the reference calculation within 2e-5 at float32 or 1e-9 at float64, in eV, eV/Å and eV/Å³ for energy, forces and stress, and five repeated evaluations must agree with the first within 2e-5. *Adhesion* is the Cu/Ni adhesion value from the doctor's adhesion workflow in eV/Å²; it checks the workflow and is not a physical result. *GPU minus CPU adhesion* is the adhesion of the GPU row minus the adhesion of the CPU row for the same family and dtype, in eV/Å², with that sign in every table. *Warm median* is defined under :ref:`Terms <sec-workers-terms>`; on a four-atom cell it measures the overhead of one call on that node and not the speed of the model. A digest written with eight characters and three dots is the first eight characters of a SHA-256, enough to tell the files on this page apart and not enough to verify a download. Energies are not comparable between rows, because each model has its own reference.

.. _sec-workers-which-worker-code-produced-these-rows:

Which worker code produced these rows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Rerun the doctor before you compare a new result with any row on this page, because the worker code has changed since most rows were recorded. ``adapter_sha256`` is the SHA-256 of ``calm/calculators/_worker.py``, and CALM records it with every result. It was ``d7871788...`` when the rows that quote it were recorded, on 22 and 23 December 2026. Two later changes to that file, the first adding the PET branch and the second adding the Nequix and newer SevenNet branches, changed its hash, which in this tree begins ``d7518f10``. The rows that quote ``d7871788...`` were not run again after those two changes. The change that made registration accept ``cuda`` for CHGNet, MACE and SevenNet did not touch ``_worker.py``, so it alone left the adapter hash as it was. The adapter hash of the PET rows and of the Nequix and newer SevenNet rows is not recorded on this page.

.. _sec-workers-mattersim-orb-and-matgl:

MatterSim, Orb and MatGL
^^^^^^^^^^^^^^^^^^^^^^^^

Create these three from ``mattersim-linux-x86_64.yml``, ``orb-linux-x86_64.yml`` and ``matgl-linux-x86_64.yml``, and register them with ``device="cpu"`` or ``device="cuda"``. The recipes are CPU recipes for Linux x86-64; each pins ``torch==2.13.0``, with ``mattersim==1.2.5``, ``orb-models==0.7.0`` and ``matgl==4.0.3`` respectively. No recipe exists for macOS, and registration refuses ``mps`` because no MPS run exists for these three.

.. code-block:: bash

   conda env create -p "$ROOT/mattersim" -f environments/workers/mattersim-linux-x86_64.yml
   python -m engineering.qualification.mlip_doctor mattersim --prefix "$ROOT/mattersim" \
       --checkpoint "$ROOT/mattersim.pth" --dtype float32 --stress --adhesion

``$ROOT/mattersim.pth`` stands for your local copy of the checkpoint. Add ``--device cuda`` on a node with an AMD GPU and a ROCm prefix. Orb also needs ``--head orb_v3_conservative_inf_omat``, and MatGL takes a model directory as ``--checkpoint``.

Give each of the three a trusted local path and never a model name, so that no loader reaches the network. Every ``orb_v3_*`` factory otherwise defaults ``weights_path`` to a public URL, and CALM passes the verified local file explicitly.

Copy a MatGL model into a real directory before you register it, for example with ``cp -rL <snapshot> "$ROOT/matgl-model"``. MatGL resolves a pretrained name through the Hugging Face Hub into a snapshot made of symlinks to content-addressed blobs, and CALM's directory digest refuses symlinks. Registering the snapshot itself fails with ``SavedModel must be self-contained without symlinks``; the message says SavedModel because GRACE directories pass through the same check. The digest covers every file in the directory, so a changed weight file is a different potential.

MatterSim loads with ``load_training_state=False``, so optimizer state in a training checkpoint cannot change the evaluated model. MatGL reports stress in eV/Å³ instead of its calculator default of GPa. MatGL passing the stress check is the evidence for that ``stress_unit`` setting: a wrong unit would show as an error near the conversion factor and not as 3.5e-05.

**Recorded runs.** Six doctor runs with ``--stress`` and ``--adhesion``, recorded on 22 and 23 December 2026 with adapter hash ``d7871788...``, all exited 0. All six were made on a shared login node of a Linux x86-64 cluster and not inside a scheduler allocation; the name and CPU model of that node are not recorded in this repository.

CPU, Linux x86-64, float32 (PyTorch 2.13.0, ASE 3.29.0, NumPy 2.4.6, SciPy 1.18.0, Python 3.12.13, glibc 2.28):

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - Checkpoint digest
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Max force (eV/Å)
     - Adhesion (eV/Å²)
   * - ``mattersim``
     - ``28b0b0b0...``
     - 3.7958e-05
     - -17.9652
     - 0.4474
     - 0.1956784764215166
   * - ``orb``
     - ``0a41ef11...``
     - 3.9236e-06
     - -16.6261
     - 0.4392
     - 0.20920031393724073
   * - ``matgl``
     - ``e4c88a0f...``
     - 3.5449e-05
     - -44.1258
     - 0.3948
     - 0.24426466750426182

AMD Instinct MI300A GPU through the ``cuda`` device, float32, ROCm 6.3:

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - PyTorch
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Adhesion (eV/Å²)
     - GPU minus CPU adhesion (eV/Å²)
   * - ``mattersim``
     - 2.7.0+rocm6.3
     - 4.0003e-05
     - -17.9652
     - 0.19567813869688616
     - -3.4e-07
   * - ``matgl``
     - 2.7.0+rocm6.3
     - 2.4956e-05
     - -44.1258
     - 0.24426451740442606
     - -1.5e-07
   * - ``orb``
     - 2.9.1+rocm6.3
     - 1.7451e-05
     - -16.6261
     - 0.20920067980559034
     - 3.7e-07

The checkpoints were MatterSim v1.0.0 1M, Orb ``orb-v3-conservative-inf-omat-20250404`` and MatGL ``TensorNet-PES-MatPES-r2SCAN-2025.2``. The MatterSim and Orb digests are of the downloaded file, and the MatGL digest is of the copied model directory.

**The GPU rows cannot be rebuilt from this tree.** No ROCm recipe exists for MatterSim, Orb or MatGL. The three GPU rows come from two prefixes that have no recipe here: MatterSim and MatGL from one with PyTorch 2.7.0+rocm6.3 and mattersim 1.2.3, and Orb from one with PyTorch 2.9.1+rocm6.3, because orb-models 0.7.0 requires PyTorch 2.8 or newer. The CPU rows ran with PyTorch 2.13.0, and the CPU recipe pins mattersim 1.2.5. The *GPU minus CPU adhesion* column for these three therefore mixes a device difference with a version difference. The matgl version in the GPU prefix is not recorded, and neither is which build of PyTorch 2.13.0 the bare pin installed for the CPU rows. Read each row against its own versions.

ROCm presents the AMD GPU through the ``torch.cuda`` interface, so the GPU rows are what the ``cuda`` device drives on that node. A ROCm build and a CUDA build of PyTorch differ by ``torch.version.hip`` and never by the device name.

**MatGL and the requested device.** Check a new family on a GPU before you trust its device handling; a CPU pass says nothing about it. MatGL's ``load_model`` returns a model on the CPU and its ``PESCalculator`` takes no device argument, so the worker moves the model to the device you request. After loading, the worker checks where the parameters are and stops with a message such as ``Unexpected device or dtype: cpu, torch.float32`` if they are elsewhere. The doctor's reference calculation moves the model in the same way, so a GPU worker is compared with a GPU reference calculation. On the CPU that check passes whether or not the model was moved, which is why only a GPU run can test it.

**Orb on an AMD GPU.** You do not need to set anything: CALM changes two Orb defaults so that Orb runs correctly on an AMD GPU. Set them yourself if you run Orb on an AMD GPU outside CALM.

* Neighbour list. Orb's default graph builder goes through ``nvalchemiops``, whose ``warp`` backend finds a device by indexing its own list of CUDA devices. Under ROCm the device type is ``cuda`` and that list is empty, so the default fails with ``IndexError: list index out of range`` inside a neighbour-list helper, naming no device and no vendor. When ``torch.version.hip`` is set, CALM selects the ``knn_brute_force`` builder, which uses only PyTorch. Measured on the CPU, it reproduces the energy of the default builder to every printed digit: it changes which device builds the graph and not the graph.
* Precision. Orb defaults to ``precision="float32-high"``, which changes nothing on a CPU and selects reduced-precision matrix multiplication on a GPU. On one MI300A, for a 32-atom fcc cell, that default moved the energy by 2.9e-03 eV, inflated the trace of the stress by 3.8% and raised the largest force on a perfect crystal from 1.5e-06 to 1.3e-04 eV/Å, where symmetry requires zero. CALM sets ``float32-highest``, which brought the energy of that cell to within 3.8e-05 eV of the CPU result. The element, the checkpoint and the date of this measurement are not recorded.

Neither setting can be observed in a CPU run.

Warm medians are not quoted for these three: they are single runs, and the test cell has four atoms, so a CPU-to-GPU ratio would measure the overhead of launching a call and not throughput. MatterSim reproduced bit for bit between CPU runs, and Orb and MatGL varied at the 1e-07 level, so trailing digits of the adhesion values are not significant. The number of repeated runs is not recorded.

.. _sec-workers-chgnet-mace-and-sevennet-on-linux-x86-64:

CHGNet, MACE and SevenNet on Linux x86-64
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create a CPU prefix from ``chgnet-linux-x86_64.yml``, ``mace-linux-x86_64.yml`` or ``sevennet-linux-x86_64.yml``, and an AMD GPU prefix from ``chgnet-linux-x86_64-rocm.yml``, ``mace-linux-x86_64-rocm.yml`` or ``sevennet-linux-x86_64-rocm.yml``. ``calm.Potential.isolated`` accepts ``cpu``, ``mps`` or ``cuda`` for these three families. The worker builds the model on the device you name and then checks that the loaded parameters are on it.

The CHGNet commands are in :ref:`Create and check a worker on Linux <sec-workers-create-and-check-a-worker-on-linux>`. For SevenNet-0 and for MACE they become:

.. code-block:: bash

   conda env create -p "$ROOT/sevennet" -f environments/workers/sevennet-linux-x86_64.yml
   export SEVEN="$ROOT/sevennet/lib/python3.11/site-packages/sevenn/pretrained_potentials/SevenNet_0__11Jul2024/checkpoint_sevennet_0.pth"
   python -m engineering.qualification.mlip_doctor sevennet --prefix "$ROOT/sevennet" --checkpoint "$SEVEN" --dtype float32 --stress --adhesion

   conda env create -p "$ROOT/mace-rocm" -f environments/workers/mace-linux-x86_64-rocm.yml
   python -m engineering.qualification.mlip_doctor mace --prefix "$ROOT/mace-rocm" --checkpoint "$ROOT/mace-mpa-0-medium.model" \
       --device cuda --head default --stress --adhesion

``$ROOT/mace-mpa-0-medium.model`` stands for your local copy of the checkpoint. The MACE line runs at the default float64 and passes ``--head default`` because MACE-MPA-0 medium names its head in lower case; the rule is under :ref:`Checkpoint and head rules <sec-workers-checkpoint-and-head-rules>`.

Compare a CPU row with a GPU row of these families as a device difference and not a version difference: the CPU recipes pin ``torch==2.8.0+cpu`` and the ROCm recipes ``torch==2.8.0+rocm6.3``, the same PyTorch version from two build vendors. These six recipes do not use a bare ``torch==2.8.0``, because on ``linux-x86_64`` that resolves to the CUDA wheel of the default index and lets the index, not the recipe, name the vendor.

**Recorded runs.** Eight doctor runs on the test cell with ``--stress`` and ``--adhesion``, recorded on 22 and 23 December 2026 with adapter hash ``d7871788...``, all exited 0 (Python 3.11.18, ASE 3.26.0, NumPy 2.2.6, SciPy 1.15.3, glibc 2.28). Whether they ran on a login node or inside a scheduler allocation is not recorded.

CPU, ``torch 2.8.0+cpu``:

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - dtype
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Max force (eV/Å)
     - Adhesion (eV/Å²)
     - Warm median (s)
   * - ``chgnet``
     - float32
     - 2.5672e-05
     - -17.8817
     - 0.3091
     - 0.1909328449646011
     - 7.139
   * - ``sevennet``
     - float32
     - 1.6470e-05
     - -17.8715
     - 0.4100
     - 0.20696215652392808
     - 7.133
   * - ``mace``
     - float32
     - 4.5311e-05
     - -17.9803
     - 0.4227
     - 0.2055268268445912
     - 5.324
   * - ``mace``
     - float64
     - 3.7337e-11
     - -17.9803
     - 0.4227
     - 0.20552651840808256
     - 4.591

AMD Instinct MI300A GPU through the ``cuda`` device, ``torch 2.8.0+rocm6.3`` (HIP 6.3.42131):

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - dtype
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Adhesion (eV/Å²)
     - GPU minus CPU adhesion (eV/Å²)
     - Warm median (s)
   * - ``chgnet``
     - float32
     - 1.5095e-05
     - -17.8817
     - 0.19093307011435473
     - 2.3e-07
     - 0.0327
   * - ``sevennet``
     - float32
     - 2.8283e-05
     - -17.8715
     - 0.2069620814740102
     - -7.5e-08
     - 0.0512
   * - ``mace``
     - float64
     - 4.1081e-11
     - -17.9803
     - 0.205526518408082
     - -5.6e-16
     - 0.0365
   * - ``mace``
     - float32
     - 1.9512e-05
     - -17.9803
     - 0.2055269018945091
     - 7.5e-08
     - 0.0317

CPU and MI300A adhesion agree to 2.3e-07 eV/Å² or better at float32. At float64 MACE agrees to 5.6e-16 eV/Å², so the float32 spread comes from the precision and not from the device.

Do not read the warm medians as a model-speed comparison. The warm median is 126 to 218 times shorter on the MI300A than on the CPU, which is the ratio of the two columns above (4.591 s to 0.0365 s for MACE at float64, 7.139 s to 0.0327 s for CHGNet). On a four-atom test cell that ratio measures the overhead of one call on each device, as it does for MatterSim, Orb and MatGL above, where the same quantity is left out for that reason. The CPU values of 4.591 to 7.139 s are single runs; the number of threads and the load on the node are not recorded. The cold time is dominated by import and model loading and is not a device measurement either.

The checkpoints are the CHGNet 0.3.0 file packaged with ``chgnet``, the SevenNet-0 ``11Jul2024`` file packaged with ``sevenn``, and ``mace-mpa-0`` medium (``75428afe...``). Registration pins the CHGNet and SevenNet identity to an exact digest, and both packaged files match it.

Read a float32 stress error for MACE as a floor set by the dtype and not as a defect. The two MACE dtypes are one model, and the published file stores float64: the stress and its finite-difference check differ by 4.5e-05 eV/Å³ at float32 and by 3.7e-11 eV/Å³ at the precision of the checkpoint.

.. _sec-workers-pet-on-linux-x86-64:

PET on Linux x86-64
^^^^^^^^^^^^^^^^^^^

Create the PET prefix from ``pet-linux-x86_64-rocm.yml`` and register it with ``device="cpu"``. This is PET's only recipe. Its name reflects the ROCm build of PyTorch in the prefix (``torch==2.9.1+rocm6.3``), but PET runs on the CPU only and registration refuses ``cuda``.

.. code-block:: bash

   conda env create -p "$ROOT/pet" -f environments/workers/pet-linux-x86_64-rocm.yml
   python -m engineering.qualification.mlip_doctor pet --prefix "$ROOT/pet" --checkpoint "$ROOT/pet-mad-s-v2.0.0.ckpt" \
       --dtype float32 --stress --adhesion

Keep the published file name, here ``pet-mad-s-v2.0.0.ckpt``. PET is the ``pet`` family and is read through ``upet`` 0.4.0, which takes the model, size and version from the name. It accepts float32 or float64 and no head. Forces and stress are energy derivatives; the direct-prediction heads are not used, because they do not conserve energy.

**Recorded runs.** Three doctor runs on a Linux x86-64 login node, on the CPU (PyTorch 2.9.1+rocm6.3, ASE 3.29.0, NumPy 2.4.6, SciPy 1.18.0, Python 3.12), all exited 0. Their adapter hash and date are not recorded on this page.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Model
     - dtype
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Max force (eV/Å)
     - Adhesion (eV/Å²)
   * - PET-MAD S 2.0.0
     - float32
     - 1.2049e-05
     - -16.1405
     - 0.4096
     - 0.2711224814
   * - PET-MAD S 2.0.0
     - float64
     - 4.2642e-08
     - -16.1405
     - 0.4096
     - 0.2711225137
   * - PET-OAM L 0.1.1
     - float32
     - 1.2905e-05
     - -17.9621
     - 0.4204
     - 0.2067000447

The digests are ``60d9eaba...`` for PET-MAD S 2.0.0 (r2SCAN) and ``d0323ca9...`` for PET-OAM L 0.1.1 (PBE). Both files are BSD-3-Clause. The two models are trained to different functionals, so their rows are not comparable.

**Do not read small energy differences between interfaces at different twist angles as physical.** PET is only approximately rotation invariant. Turning a two-atom cell through 20 random orientations moved the energy by 0.18 meV/atom (standard deviation) for PET-MAD S and by 0.06 meV/atom for PET-OAM L. Which cell was turned, the dtype, the random seed and the date are not recorded.

The doctor's stress check strains the cell symmetrically, so it does not rotate the crystal. With a one-sided shear, which also rotates the crystal, PET-MAD S at float64 misses the 1e-6 eV/Å³ limit by 2.6e-05, which is exactly the derivative under that rotation; with symmetric strain the error is 4.3e-08. The MACE and MatterSim stress errors are the same under either strain.

No GPU result exists for PET. On ``cuda`` the neighbour list goes through ``nvalchemiops`` and ``warp``, which has no AMD support, so a ROCm run is expected to need the list built on the CPU. That has not been tested.

Set ``HIP_VISIBLE_DEVICES=-1`` if a CPU run times out while the worker starts. On a node whose GPU driver is slow to answer, importing the neighbour-list library can outlast the worker timeout, and that setting skips the query.

.. _sec-workers-nequix-newer-sevennet-files-and-mace-mp-0:

Nequix, newer SevenNet files and MACE-MP-0
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create the Nequix prefix from ``nequix-linux-x86_64.yml``. The newer SevenNet files use the ``sevennet`` family and MACE-MP-0 medium the ``mace`` family, with the recipes named in the previous subsection.

.. code-block:: bash

   conda env create -p "$ROOT/nequix" -f environments/workers/nequix-linux-x86_64.yml
   python -m engineering.qualification.mlip_doctor nequix --prefix "$ROOT/nequix" --checkpoint "$ROOT/nequix-oam-1-pft.nqx" \
       --dtype float32 --stress --adhesion

``$ROOT/nequix-oam-1-pft.nqx`` stands for your local copy of the checkpoint; any name ending in ``.nqx`` is accepted.

Nequix is the ``nequix`` family: a published ``.nqx`` file (``4ce693d6...`` for OAM-1 PFT), on the CPU, at float32, with no head. The worker runs it through JAX, which reads that file as it is; Nequix's PyTorch route converts the file, writes a copy beside it and picks its own device. Nequix accepts a cell that is periodic in all three directions or in none.

``sevennet`` accepts four files, which it identifies by SHA-256:

* SevenNet-0 11Jul2024, ``7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36``
* SevenNet-l3i5, ``a7ff190d41efe5b8317a03d20a468e4036a1a3e64e0b14fdbab64ac3f4bfc09d``
* SevenNet-Omni, ``ca81bd3aac9fc2696c93dd386615f5a0fe41b92ab9ed7f69fa9526baaa9bab64``
* SevenNet-Omni-i12, ``771543388f360d2762e09f62de685bfb85e9f637a06575f2545f03974d6f0522``

The two Omni files answer for one of thirteen training sets, and the head must name it, for example ``mpa`` (PBE+U) or ``matpes_r2scan``; the full list is under :ref:`Checkpoint and head rules <sec-workers-checkpoint-and-head-rules>`. SevenNet-l3i5, SevenNet-Omni and SevenNet-Omni-i12 have no GPU row.

MACE-MP-0 medium (``01bfe221...``) names its head ``Default``, so it needs no ``--head``.

**Recorded runs.** Six doctor runs on a Linux x86-64 login node, on the CPU at float32, all exited 0. The package versions of these runs, the prefixes they used, their adapter hash and their date are not recorded on this page.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Model
     - Head
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Max force (eV/Å)
     - Adhesion (eV/Å²)
   * - Nequix OAM-1 PFT
     - none
     - 3.5050e-05
     - -17.9805
     - 0.4171
     - 0.2024346577
   * - SevenNet-l3i5
     - none
     - 2.8899e-05
     - -17.9353
     - 0.4819
     - 0.2050413289
   * - SevenNet-Omni
     - ``mpa``
     - 3.0476e-05
     - -17.9670
     - 0.4313
     - 0.2021365969
   * - SevenNet-Omni
     - ``matpes_r2scan``
     - 3.9925e-05
     - -44.2618
     - 0.4017
     - 0.2435459895
   * - SevenNet-Omni-i12
     - ``mpa``
     - 1.6130e-05
     - -17.9631
     - 0.4269
     - 0.2067515665
   * - MACE-MP-0 medium
     - ``Default``
     - 2.7923e-05
     - -17.8583
     - 0.3349
     - 0.1943995508

Two further results are quoted without a table row: MACE-MP-0 medium at float64 gave 1.0e-10, and SevenNet-0 run through the same worker code as the newer files passes with 1.5e-05. Both are quoted beside the stress errors above; the quantity and unit are not stated with them, and the machine and date are not recorded.

.. _sec-workers-grace-on-linux-x86-64:

GRACE on Linux x86-64
^^^^^^^^^^^^^^^^^^^^^

Create the GRACE prefix from ``grace-linux-x86_64.yml``, then follow the commands in the :ref:`GRACE <sec-workers-grace>` section from the ``pip check`` line on, with ``sha256sum -c -`` in place of ``shasum -a 256 -c -``.

.. code-block:: bash

   conda env create -p "$ROOT/grace" -f environments/workers/grace-linux-x86_64.yml

The Linux recipe carries the same pins as the macOS one. GRACE is CPU only and has no GPU recipe: registration accepts ``cpu`` with ``float64`` for this family, and the worker disables GPU visibility. On a node with an AMD GPU, TensorFlow still probes for a CUDA device during import and logs ``cuInit: CUDA_ERROR_NO_DEVICE``; the run is unaffected and exits 0.

**Check eligibility before installing or downloading.** The Academic Software Licence governs TensorPotential and the GRACE weights, and the model repository treats download or use as agreement. CALM bundles neither.

**Recorded run.** One doctor run, recorded on 22 or 23 December 2026 with adapter hash ``d7871788...``, exited 0. It used ``GRACE-1L-OMAT`` at the pinned revision; the downloaded file ``GRACE-1L-OMAT-model.tar.gz`` has SHA-256 ``cc72ebdf...`` and was verified before extraction. The machine is not recorded.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - dtype
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Max force (eV/Å)
     - Adhesion (eV/Å²)
     - Warm median (s)
   * - ``grace``
     - float64
     - 1.3218e-10
     - -16.6426
     - 0.4360
     - 0.20123960026337362
     - 0.0202

The digest that CALM records for the model is computed over the extracted directory, so it differs from the SHA-256 of the downloaded file.

.. _sec-workers-nequip-and-allegro-on-mi300a:

NequIP and Allegro on MI300A
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create the prefix from ``nequip-linux-x86_64-rocm.yml``, the one Linux recipe for this family, and use a checkpoint compiled for the device you request. ``calm.Potential.isolated`` accepts ``cpu`` or ``cuda`` for the ``nequip`` family.

.. code-block:: bash

   conda env create -p "$ROOT/nequip-rocm" -f environments/workers/nequip-linux-x86_64-rocm.yml

A NequIP or Allegro checkpoint is compiled before use, and the compiled checkpoint is tied to the device it was compiled for. A checkpoint compiled for the CPU and one compiled for a GPU have different digests, so CALM treats them as two different potentials. CALM cannot tell from the file which device it was compiled for: the file records ``model_dtype``, ``r_max``, ``num_types`` and ``type_names`` but **not the device**. Registration therefore accepts either one, and a mismatch shows only when the worker has built the calculator and checks its device.

Keep a record of the package and compiler versions that compiled the checkpoint; the NequIP developers recommend this. ``nequip-linux-x86_64-rocm.yml`` pins the versions that compiled the Allegro-OAM-L 0.1 checkpoint of the row below (``torch==2.7.0+rocm6.3``, ``nequip==0.19.0``), which are older than those in the macOS recipe. Compile the model again before you raise them.

**Recorded run.** One doctor run, recorded on 22 or 23 December 2026 with adapter hash ``d7871788...``, exited 0. It used ``Allegro-OAM-L 0.1`` compiled for ``cuda`` against ``torch 2.7.0+rocm6.3`` and ran on an AMD Instinct MI300A GPU.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Family
     - Model
     - dtype
     - Max stress error (eV/Å³)
     - Energy (eV)
     - Adhesion (eV/Å²)
     - Warm median (s)
   * - ``nequip``
     - Allegro-OAM-L 0.1
     - float32
     - 3.0532e-05
     - -17.9829
     - 0.20186233101578363
     - 0.0200

The same compiled checkpoint, run in a separate prefix with identical pins, gave 0.20186247920752260 eV/Å², so the value reproduces across prefixes to 1.5e-07 eV/Å².

No CPU row is reported, and the tree has no Linux CPU recipe for this family. The CPU checkpoints available for these runs were in the ``torch.export`` ``.pt2`` form, which registration refuses: it requires a TorchScript file whose name ends in ``.nequip.pth``. Compiling one for the CPU is the step that remains before the two devices can be compared for this family.

.. _sec-workers-other-frameworks-to-evaluate:

Other frameworks to evaluate
----------------------------

The table lists upstream entry points that have **no CALM worker family**. CPU, MPS, stress and eligibility for each checkpoint remain unverified. Check model terms independently of package licensing. Orb, MatterSim, MatGL and PET are worker families and are documented in :ref:`Linux x86-64 worker families <sec-workers-linux-x86-64-worker-families>`.

.. list-table::
   :header-rows: 1
   :class: calm-table

   * - Framework and example
     - Upstream ASE route
     - Remaining checks
   * - `DeePMD/DPA <https://docs.deepmodeling.com/projects/deepmd/en/latest/model/pretrained.html>`__, DPA-3.2-5M
     - `deepmd.calculator.DP <https://docs.deepmodeling.com/projects/deepmd/en/stable/autoapi/deepmd/calculator/index.html>`__
     - `LGPL-3.0 code <https://github.com/deepmodeling/deepmd-kit>`__. Select a materials head and verify its terms, model format and runtime.

AIMNet2 is outside this periodic solid-interface comparison. No external worker or HPC service is required.

.. _sec-workers-canonical-api-links:

Canonical API links
-------------------

See :doc:`Potential and settings <inputs>`, :doc:`host calculator support <calculators>` and :doc:`relaxation and references <relaxation>`. ``Potential.available()`` reports host providers. It does not probe worker prefixes.
