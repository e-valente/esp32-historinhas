"""PlatformIO target for the external model partition (not part of upload)."""

import os
from pathlib import Path
import subprocess
import sys

Import("env")
pio_env = globals()["env"]

# PlatformIO executes extra scripts without defining __file__. PROJECT_DIR is
# the sketch directory and remains valid whether pio is invoked from the repo
# root or from the sketch itself.
TOOLS = Path(pio_env.subst("$PROJECT_DIR")) / "tools"
sys.path.insert(0, str(TOOLS))
from partition_layout import partition

MODEL_OFFSET, MODEL_BYTES = partition("model")


def esptool_command(env):
    tool_dir = env.PioPlatform().get_package_dir("tool-esptoolpy")
    if not tool_dir:
        raise RuntimeError("PlatformIO esptool package not installed")
    # pioarduino installs esptool dependencies in its own managed interpreter.
    # sys.executable belongs to PlatformIO Core and need not have those packages.
    return [env.subst("$PYTHONEXE"), str(Path(tool_dir) / "esptool.py")]


def check_upload_tool(source, target, env):
    subprocess.run(esptool_command(env) + ["--help"],
                   check=True, stdout=subprocess.DEVNULL)
    print("PASS: managed esptool is runnable; no serial port opened")


def upload_model(source, target, env):
    model = Path(os.environ["STORY_MODEL"]).resolve()
    port = os.environ["STORY_PORT"]
    if not model.is_file():
        raise RuntimeError(f"model not found: {model}")
    # Never overflow into coredump. Both values come from partitions.csv, the
    # single source of truth shared with the Arduino deploy path.
    if model.stat().st_size > MODEL_BYTES:
        raise RuntimeError(
            f"model exceeds the {MODEL_BYTES}-byte partition at "
            f"{MODEL_OFFSET:#x}: {model}")
    subprocess.run(
        esptool_command(env) + ["--chip", "esp32s3",
          "--port", port, "--baud", "921600", "write_flash", f"{MODEL_OFFSET:#x}", str(model)],
        check=True,
    )


pio_env.AddCustomTarget(
    "upload_model", "$BUILD_DIR/firmware.bin", upload_model,
    title="Upload Historinhas model",
    description=f"Write model partition at {MODEL_OFFSET:#x}",
)

pio_env.AddCustomTarget(
    "check_upload_tool", None, check_upload_tool,
    title="Check managed flashing tool without a board",
    description="Run esptool --help with the framework's Python; no serial access",
)
