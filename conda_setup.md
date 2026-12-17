# tt-metal conda setup (boromir)

Notes for setting up tt-metal from source in a conda env. Python 3.11.

## the one thing that bit me

`pip` on this box is `~/.local/bin/pip` and points at python 3.10, NOT the conda env.
So plain `pip install ...` installs into the wrong place and nothing shows up in the env.

Always use `python -m pip` instead of `pip`.

## don't use the conda-forge package

`conda create ... tt-metalium -c conda-forge` installs a prebuilt that's older than
the firmware flashed on the cards. It loads fine but dies on device open with
`sw.major == fw.major ... SW/FW major version number out of sync`.

Build from source instead. That matches the firmware.

## steps

```bash
# 1. fresh env
conda create -n metalium python=3.11 -y
conda activate metalium

# 2. build from source (long compile)
cd ~/tt-metal
export TT_METAL_HOME=~/tt-metal
export ARCH_NAME=wormhole_b0
./build_metal.sh

# 3. install ttnn (note: python -m pip, not pip)
python -m pip install -e .

# 4. deps. requirements-dev.txt won't install as-is (mmcv doesn't build),
#    so drop mmcv/casadi and the docs include, then install the rest.
#    keep the filtered file in the same dir so the relative -r includes still resolve.
grep -viE '^(mmcv|mmcv-full|casadi)|requirements-docs' \
  tt_metal/python_env/requirements-dev.txt > tt_metal/python_env/_reqs.txt
python -m pip install -r tt_metal/python_env/_reqs.txt
rm tt_metal/python_env/_reqs.txt
```

This pins transformers to 4.53.0. Don't upgrade it, the demo breaks on 5.x.

## every new shell

```bash
conda activate metalium
cd ~/tt-metal
export TT_METAL_HOME=~/tt-metal
export ARCH_NAME=wormhole_b0
```

## check it works

```bash
# device opens
python -c "import ttnn; d=ttnn.open_device(device_id=0); print('ok'); ttnn.close_device(d)"

# the readme example
python -m ttnn.examples.usage.run_op_on_device
```

## run the llama demo

```bash
export HF_TOKEN=<token>
export HF_MODEL=meta-llama/Llama-3.1-8B
python -m pytest models/tt_transformers/demo/simple_text_demo.py -k "performance and batch-1"
```

## if i blow it away and start over

```bash
conda env remove -n metalium -y
rm -rf ~/tt-metal/build ~/tt-metal/build_Release ~/tt-metal/python_env \
       ~/tt-metal/.ttnn_runtime_artifacts ~/tt-metal/generated
# weights in ~/.cache/huggingface are fine to keep
```

Don't touch the `ttxla_311` env, that's a different project.
The `.so` has to be built for the same python you run it with. If you change
python versions, wipe the build dirs above and rebuild.
