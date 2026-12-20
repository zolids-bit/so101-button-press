# SO-101 button press

This repository records SO-101 demonstrations, prepares local LeRobot datasets, trains ACT, and runs a saved policy. Run commands in PowerShell from the repository root with `.venv\Scripts\python.exe`. Arm ports, calibration IDs, cameras, and recording timing come from a local `training_data/button_press/setup.json` copied from [setup.example.json](training_data/button_press/setup.example.json).

![Repository workflow](docs/repo_workflow.png)

## Set up a new Windows laptop

Use Windows and Python 3.12. Install Git and Python, clone this repository, then create the environment from its root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install the matching PyTorch and TorchVision pair **before** the rest of the requirements. Choose the CPU build on a laptop without a compatible NVIDIA GPU:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

For NVIDIA CUDA 12.6, use this build instead. For other CUDA versions, use the matching command in [PyTorch's previous-version instructions](https://pytorch.org/get-started/previous-versions/) for the same `2.14.1` / `0.29.1` pair:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Then install the remaining packages, verify PyTorch, and copy the device template:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
Copy-Item training_data\button_press\setup.example.json training_data\button_press\setup.json
```

Edit `setup.json`: replace the four `<...>` values with the ports and calibration IDs for your leader and follower, then set the wrist and front camera indexes. The camera settings in the template use Windows DirectShow. Each laptop may assign different COM ports and camera indexes. `setup.json` is ignored by Git so your local settings are preserved. To identify serial ports, run `.\.venv\Scripts\lerobot-find-port.exe`; to identify cameras, run the scan command in [Prepare the scene](#1-prepare-the-scene).

Calibrate each arm on the new laptop with the IDs you entered in `setup.json` (reuse an existing calibration when LeRobot offers it):

```powershell
$setup = Get-Content training_data\button_press\setup.json -Raw | ConvertFrom-Json
& .\.venv\Scripts\lerobot-calibrate.exe --robot.type=so101_follower "--robot.port=$($setup.follower.port)" "--robot.id=$($setup.follower.id)"
& .\.venv\Scripts\lerobot-calibrate.exe --teleop.type=so101_leader "--teleop.port=$($setup.leader.port)" "--teleop.id=$($setup.leader.id)"
```

Install an FFmpeg build with shared libraries available on `PATH` for video decoding, following the [LeRobot installation guide](https://github.com/huggingface/lerobot/blob/main/docs/source/installation.mdx); check it with `ffmpeg -version`. Then run the camera preview and `teleop.py --plan` below. Training defaults to CUDA with bf16 precision. On a CPU-only laptop, use `train.py --device cpu`; CPU training may be slow. On CUDA hardware without bf16 support, use `--mixed-precision no`. Rollout and evaluation also accept `--device cpu`.

Recordings, checkpoints, reports, and local settings are excluded from Git. A fresh clone can collect new data and train a new model, but cannot run an existing checkpoint until its model files are supplied separately.

## Choose a workflow

| What you want to do | Use | When to use it |
| --- | --- | --- |
| Record several episodes in one session | `collect.py record` | Use a timed reset interval between episodes. Episodes have consecutive indices. |
| Record episodes that you can replace separately | `slots.py record` | Use stable slot numbers and reset the scene at the prompt before each recording. |
| Train a model | `train.py` | Use after `collect.py merge` or `slots.py build` has made a training dataset. |
| Run a saved model | `run_act.py` | Use after training and selecting a checkpoint. |

`collect.py` and `slots.py` are two ways to record demonstrations. Choose one for a collection. They both write local LeRobot data; `train.py` reads a prepared dataset and does not record anything.

## 1. Prepare the scene

Check the camera views, especially after reconnecting USB devices. This preview opens the cameras without moving the robot:

```powershell
.\.venv\Scripts\python.exe training_data\button_press\collect.py cameras --seconds 5
```

To practice moving the follower with the leader and view both cameras without saving an episode, use `teleop.py`. It runs until Ctrl+C; `--duration` gives a timed run, and `--plan` only prints the LeRobot command.

```powershell
.\.venv\Scripts\python.exe training_data\button_press\teleop.py --plan
.\.venv\Scripts\python.exe training_data\button_press\teleop.py
```

For a camera index scan, run `.\.venv\Scripts\lerobot-find-cameras.exe opencv --output-dir outputs/camera_samples/camera_scan`, inspect the images, then update `setup.json` if needed.

## 2. Record demonstrations

### Continuous sessions: `collect.py <action>`

Use this when you want several demonstrations in one recording command. The follower follows the leader during the reset interval between episodes. A new session needs a new name; `--resume` adds episodes to an existing session with the **same** target and setup.

| Action | When to use it |
| --- | --- |
| `cameras` | Preview configured cameras and save snapshots. |
| `plan` | Inspect recording arguments without connecting arms or creating a dataset. |
| `record` | Capture episodes. With `--resume`, `--episodes` is the number **added**. |
| `check` | Verify saved episode, frame, and video counts. Use `--slot` to check one numbered slot. |
| `view` | Open a saved continuous episode in Rerun for visual review. |
| `merge` | Make a timestamped training dataset from one or more completed continuous sessions. |

```powershell
$session = Read-Host 'New session name'
$target = Read-Host 'Target (either, red, or green)'
$count = [int](Read-Host 'Episodes to record')
.\.venv\Scripts\python.exe training_data\button_press\collect.py plan --session $session --target $target --episodes $count
.\.venv\Scripts\python.exe training_data\button_press\collect.py record --session $session --target $target --episodes $count
.\.venv\Scripts\python.exe training_data\button_press\collect.py check --session $session
$episode = [int](Read-Host 'Zero-based episode index to review')
.\.venv\Scripts\python.exe training_data\button_press\collect.py view --session $session --episode $episode
```

Review every demonstration before training. `check` verifies file structure, but only visual or physical review can confirm a button press. During recording, Right arrow ends the current interval early, Left arrow discards and repeats the current episode, and Esc ends the session. Recording begins when LeRobot announces it.

After review, use `record --resume` if you need more episodes. Use `merge` to prepare them for training:

```powershell
$more = [int](Read-Host 'Additional episodes (0 to skip)')
if ($more -gt 0) {
    .\.venv\Scripts\python.exe training_data\button_press\collect.py record --session $session --target $target --episodes $more --resume
}
.\.venv\Scripts\python.exe training_data\button_press\collect.py merge --session $session
```

`--session` names the output collection. On `merge`, optional `--sessions` lists source sessions in order. If you omit `--sessions`, the source is the session named by `--session`. Combine sessions only when their tasks and setup belong in the same training dataset.

### Replaceable episodes: `slots.py <action>`

Use this when each demonstration should keep a stable slot number. The recorder pauses for Enter before every slot so you can reset the scene. An existing slot is never silently overwritten.

| Action | When to use it |
| --- | --- |
| `plan` | Inspect the recording arguments for selected slots. |
| `record` | Record one episode per selected slot. |
| `list` | Show active slots in a session. |
| `view` | Review one slot in Rerun. |
| `clear` | Archive selected slots so their numbers can be recorded again. |
| `build` | Merge all active slots into a timestamped training dataset. |

```powershell
$session = Read-Host 'Session name'
$target = Read-Host 'Target (either, red, or green)'
$slots = Read-Host 'Slot numbers, separated by commas'
.\.venv\Scripts\python.exe training_data\button_press\slots.py plan --session $session --target $target --episodes $slots
.\.venv\Scripts\python.exe training_data\button_press\slots.py record --session $session --target $target --episodes $slots
.\.venv\Scripts\python.exe training_data\button_press\slots.py list --session $session
.\.venv\Scripts\python.exe training_data\button_press\slots.py build --session $session
```

For `view` and `clear`, pass `--episodes` with the slot number to inspect or replace. `clear` moves the old recording into the slot archive; run `build` again after changing active slots.

### Session and task names

`--session` identifies a recording collection. `--target` selects its task label: `either`, `red`, or `green`. `either` means either button is a valid demonstration; it does not teach the model to choose a color on request. A change of task or setup needs a new session; `collect.py --resume` checks that both still match the saved session. `--sessions` is only for the continuous `merge` action and lists its source collections. A task outside the three current targets requires updating the task labels in `collect.py` and the rollout options in `run_act.py`, then collecting demonstrations and training a new model.

## 3. Train a model

Use `train.py` after preparing a dataset. Choose `--source continuous` after `collect.py merge`, or `--source individual` after `slots.py build`. `--source continuous-raw` reads an original continuous recording directly. Training chooses the newest complete prepared merge for the named session. Give each new run an empty output directory.

```powershell
$source = Read-Host 'Training source (continuous or individual)'
$run = Read-Host 'New model output directory'
.\.venv\Scripts\python.exe training_data\button_press\train.py --session $session --source $source --output-dir $run --plan
.\.venv\Scripts\python.exe training_data\button_press\train.py --session $session --source $source --output-dir $run
```

The default budget is 9 epochs with batch size 8 and a 20% episode validation split. `--steps` selects a fixed step budget instead of `--epochs`. For a dataset outside these session folders, use `--dataset-root` together with `--repo-id`. Optional `trim.py` makes a separate motion-trimmed copy of a prepared dataset; inspect its frame windows with `--plan` before creating it.

## 4. Run and evaluate a model

After training, read the saved checkpoint marker and pass its `pretrained_model` directory to `run_act.py`. The rollout terminal waits for `/start`; `/stop` ends the session. Supervise the attempt and confirm button activation.

```powershell
$step = (Get-Content "$run\checkpoints\last_checkpoint.txt" -Raw).Trim()
$model = "$run\checkpoints\$step\pretrained_model"
$color = Read-Host 'Rollout color (red or green)'
.\.venv\Scripts\python.exe training_data\button_press\run_act.py --color $color --policy-path $model --plan
.\.venv\Scripts\python.exe training_data\button_press\run_act.py --color $color --policy-path $model --duration 15
```

To measure saved checkpoints on recorded observations without moving the robot:

```powershell
$report = Read-Host 'New evaluation report directory'
.\.venv\Scripts\python.exe training_data\button_press\evaluate_act.py --run $run --output-dir $report
.\.venv\Scripts\python.exe training_data\button_press\plot_act_evaluation.py --input-dir $report
```

## End-to-end example: continuous collection to rollout

This example asks for values so it can be reused for any supported target. Run it in order from the repository root. Review all recorded episodes before the merge, and start training only after the recordings look correct.

```powershell
$py = '.\.venv\Scripts\python.exe'
$session = Read-Host 'New session name'
$target = Read-Host 'Target (either, red, or green)'
$count = [int](Read-Host 'Episode count')
& $py training_data\button_press\collect.py cameras --seconds 5
& $py training_data\button_press\collect.py plan --session $session --target $target --episodes $count
& $py training_data\button_press\collect.py record --session $session --target $target --episodes $count
& $py training_data\button_press\collect.py check --session $session
for ($episode = 0; $episode -lt $count; $episode++) {
    & $py training_data\button_press\collect.py view --session $session --episode $episode
}
& $py training_data\button_press\collect.py merge --session $session
$run = Read-Host 'New model output directory'
& $py training_data\button_press\train.py --session $session --source continuous --output-dir $run --plan
& $py training_data\button_press\train.py --session $session --source continuous --output-dir $run
$step = (Get-Content "$run\checkpoints\last_checkpoint.txt" -Raw).Trim()
$model = "$run\checkpoints\$step\pretrained_model"
$color = Read-Host 'Rollout color (red or green)'
& $py training_data\button_press\run_act.py --color $color --policy-path $model --plan
& $py training_data\button_press\run_act.py --color $color --policy-path $model --duration 15
```

## Argument reference

Add `--help` after any script for its current options. Paths can be absolute or relative to the repository root. Session names start with a lowercase letter or digit and then use lowercase letters, digits, underscores, or hyphens.

| Script | Argument | Allowed values and meaning |
| --- | --- | --- |
| `collect.py` | `action` | Required: `plan`, `cameras`, `record`, `view`, `check`, `merge`. |
| | `--target`, `--session` | `either` (default), `red`, or `green`; session defaults to `<target>_v1`. |
| | `--episodes`, `--resume` | Positive episode count (default `5`); `--resume` appends to a compatible session. |
| | `--seconds`, `--episode`, `--slot` | Positive preview seconds (default `15`); nonnegative view index (default `0`); nonnegative slot index for `check`. |
| | `--sessions` | One or more source session names, only with `merge`. |
| `slots.py` | `action` | Required: `plan`, `record`, `list`, `view`, `clear`, `build`. |
| | `--target`, `--session` | `either`, `red`, or `green` (default); session defaults to `green_v1`. |
| | `--episodes` | Unique comma-separated nonnegative slot numbers; required for `plan`, `record`, `view`, and `clear`. `view` takes one number. |
| `train.py` | `--session` / `--dataset-root` | Choose one. An explicit dataset root requires `--repo-id`. |
| | `--source`, `--repo-id` | `individual` (default), `continuous`, or `continuous-raw`; optional dataset ID override. |
| | `--epochs` / `--steps` | Choose positive epochs (default `9`) or a positive fixed step count. |
| | `--batch-size`, `--eval-split` | Positive batch size (default `8`); validation fraction in `[0, 1)` (default `0.2`). |
| | `--device`, `--mixed-precision` | `cuda` (default) or `cpu`; `no`, `fp16`, or `bf16` (defaults to `bf16` on CUDA and `no` on CPU). |
| | `--output-dir`, `--plan` | Empty run directory; `--plan` prints the resolved command. |
| `teleop.py` | `--duration`, `--plan` | Positive seconds, or run until Ctrl+C; `--plan` prints the command. |
| `run_act.py` | `--color`, `--policy-path` | Required `green` or `red` and a checkpoint directory. |
| | `--duration`, `--device` | Positive seconds (default `15`); `cuda` (default) or `cpu`. |
| | `--front-index`, `--wrist-index`, `--plan` | Nonnegative, distinct camera index overrides; `--plan` prints the command. |
| `trim.py` | `--session`, `--source` | Required session and `individual` or `continuous`. |
| | `--output-session`, `--plan` | Separate destination name (default `<session>_trimmed`); inspect planned cuts. |
| | `--pre-roll-seconds`, `--settling-seconds` | Nonnegative context time (defaults `0.5` and `1.0`). |
| | `--arm-tolerance-degrees`, `--gripper-tolerance` | Positive motion thresholds (defaults `2.0` and `1.0`). |
| `evaluate_act.py` | `--run`, `--output-dir` | Required run and empty report directory. |
| | `--frames-per-episode`, `--batch-size`, `--checkpoint-steps`, `--device` | Positive counts (defaults `16` and `2`); optional checkpoint numbers; `cuda` (default) or `cpu`. |
| `plot_act_evaluation.py` | `--input-dir` | Required completed evaluation report directory. |
| `evaluate_act_loss_components.py` | `--run`, `--output-dir`, `--frames-per-episode`, `--batch-size`, `--device` | Required run and report directory; positive counts (defaults `8` and `2`); `cuda` (default) or `cpu`. |
| `plot_act_loss_components.py` | `--input-dir` | Required completed loss-components report directory. |

`train_act.py` is the lower-level LeRobot training wrapper. It accepts `--epochs` or LeRobot's `--steps`, plus LeRobot configuration flags; run `train_act.py --help` for the installed version's full list. `act_green_v2/train.py` is a compatibility entry point for `train.py`.

## Where files go

| Path | Contents |
| --- | --- |
| `training_data/button_press/setup.example.json` | Shareable hardware and camera template; copy to ignored `setup.json`. |
| `recordings/button_press_continuous/` | Original continuous recordings. |
| `recordings/button_press_individual/` | Active and archived numbered slots. |
| `recordings/*_mergedtraining/` | Timestamped training datasets. |
| `outputs/models/` | ACT runs and checkpoints. |
| `outputs/episode_reviews/` | Rerun episode exports. |
| `outputs/reports/` | Checkpoint reports and figures. |
