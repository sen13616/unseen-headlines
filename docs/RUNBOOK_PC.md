# Runbook: the Windows run PC

Every main run happens on one machine: the Windows 11 PC (Ryzen 7 7700, 32 GB RAM, RTX 5060 8 GB). See `docs/DECISIONS.md` D43. This page lists every step at the PC, in order. Each command is typed or pasted into **PowerShell** on the PC; Chrome Remote Desktop passes the Mac's clipboard through. Only step 8 has a part done on the Mac, and it is marked.

Rules that apply throughout:

- Never paste a key anywhere except into `.env` in step 3.
- Run `uv run python -m showdown.tools.check_commit` before every commit. It must say `OK`.
- Steps 1–6 can be done now. Step 7 is Phase 3. Step 8 comes after labelling ends. Step 9 uses commands that arrive in Phases 4–5; their final form will be confirmed then.

Open PowerShell from Start → type `PowerShell` → Windows PowerShell. Commands are run one at a time.

---

## 1. Install Git for Windows and uv (once)

```powershell
winget install --id Git.Git -e --source winget
winget install --id=astral-sh.uv -e
```

**Close PowerShell and open a new window** so it picks up the new programs. Then check both:

```powershell
git --version
uv --version
```

If `winget` isn't available, install uv with `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, and Git from https://git-scm.com/install/windows.

## 2. Clone the repository and install (once)

The first line stops Git from converting line endings. The repository's `.gitattributes` already pins them, but this is a second guard: a converted prompt file would change what the models see and break the freeze hashes.

```powershell
git config --global core.autocrlf false
cd $HOME
git clone https://github.com/sen13616/unseen-headlines.git
cd unseen-headlines
uv sync
```

`uv sync` installs Python 3.11 and all pinned packages, including the CUDA build of torch (several GB; only the first time). Every later step assumes you are in `$HOME\unseen-headlines`. In a new PowerShell window, go there first with `cd $HOME\unseen-headlines`.

## 3. Create `.env` and type in the keys (once)

```powershell
Copy-Item .env.example .env
notepad .env
```

In Notepad, type each key directly after its `=` with no spaces or quotes:

- `ANTHROPIC_API_KEY=`: needed.
- `GEMINI_API_KEY=`: needed.
- `OLLAMA_HOST=`: **leave empty**. The harness then uses `http://localhost:11434`, the Ollama on this PC.
- `HF_TOKEN=`, `FINNHUB_API_KEY=`, `X_BEARER_TOKEN=`: leave empty. They aren't used on the PC.

Save (Ctrl+S) and close Notepad. `.env` is gitignored and must never be committed.

## 4. Check that torch can see the GPU

```powershell
nvidia-smi
```

The top-right of the table shows `CUDA Version`. It must be **13.2 or higher**, because torch 2.15 for Windows is built for CUDA 13.2. If it is lower, update the NVIDIA driver (NVIDIA app → Drivers), restart, and check again.

```powershell
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), 'sm_120' in torch.cuda.get_arch_list())"
```

Expected: `2.15.0+cu132 13.2 True NVIDIA GeForce RTX 5060 True`. If the first value has no `+cu132`, torch is the CPU build: run `uv sync` again and check that you are in the repository folder.

## 5. Check Ollama and the Qwen model

```powershell
ollama --version
ollama list
```

`ollama list` must show `qwen3.5:9b-q4_K_M` with ID `56671c2ab938`. If it is missing, run `ollama pull qwen3.5:9b-q4_K_M`, and check that the ID matches afterwards.

Then run the full machine check. It loads Qwen once with a tiny made-up prompt and confirms it sits 100% in GPU memory:

```powershell
uv run python -m showdown.tools.doctor
```

Every line should be `PASS`. At this stage two `WARN` lines are expected: the LM dictionary isn't downloaded yet, and the private labels aren't on the PC yet. Any `FAIL` must be fixed before running anything. The doctor never prints keys, only whether each one is set.

`ollama ps` should also show `100% GPU` for the model. If it shows a CPU share, close other programs that use the GPU (games, browsers with hardware video, other models) and check again.

## 6. Download the Loughran-McDonald dictionary (once)

```powershell
uv run python -m showdown.tools.fetch lm_dict
```

This saves the dictionary to `data\external\lm_dict\` (gitignored) and prints its `SHA-256`. **Send that SHA-256 to Claude** in the Mac session. It gets pinned in `config/contestants.yaml` and committed before the freeze. Then, on the PC:

```powershell
git pull
uv run python -m showdown.tools.doctor
```

The dictionary line should now be `PASS`. If the download prints "Got an HTML page", open the `download_url` from `config/contestants.yaml` in a browser, save the CSV as `data\external\lm_dict\Loughran-McDonald_MasterDictionary_1993-2025.csv`, and run the fetch command again. It will check that the file parses and print the SHA-256 again.

## 7. Phase 3: smoke run (when Phase 3 starts)

Only the 14 synthetic headlines in `data/smoke/smoke.csv`. The spend should be a few cents.

```powershell
git pull
uv sync
uv run python -m showdown.run --dataset smoke --contestants vader,lm_dict,finbert_argmax,sentientmarkets_prod,qwen35_9b
uv run python -m showdown.run --dataset smoke --contestants claude_haiku_55,claude_opus_55,gemini_4_carbon
uv run python -m showdown.run --dataset smoke
```

The third command repeats everything: every row must show `cached 14`, `new 0`, and `$0.0000` spend. Then try the Batches path once (it can take up to an hour; the window can stay open while you disconnect from Chrome Remote Desktop) and the latency pass:

```powershell
uv run python -m showdown.run --dataset smoke --contestants claude_haiku_55 --runs 1 --claude-transport batch
uv run python -m showdown.run --dataset smoke --latency
```

Send Claude the printed tables and anything marked `STOPPED`. Plumbing fixes are made on the Mac and arrive here with `git pull`. When Claude says the smoke run is done, commit its outputs from the PC (step 10).

## 8. Copy the private labels from the Mac to the PC (after labelling ends)

The private labels file holds the text of the posts on X, so it never goes through GitHub, cloud storage or a USB drive. It goes over Tailscale's own file sending (Taildrop), directly between your two devices. Taildrop is in alpha: turn on **Send Files** once, in the Tailscale admin console under General settings. On the Mac, enable sharing for Tailscale once: System Settings → General → Login Items & Extensions → Sharing → Tailscale.

**On the Mac (not PowerShell):** in Finder, open the repository folder `data/fresh/private/`, right-click `labels.csv` → Share → Tailscale → choose the PC. Note the file's SHA-256 from Terminal:

```bash
shasum -a 256 data/fresh/private/labels.csv
```

**On the PC:** Tailscale (v1.34 or later) puts received files in your `Downloads` folder. Move the file into place, and print its SHA-256 to compare with the Mac's:

```powershell
New-Item -ItemType Directory -Force data\fresh\private | Out-Null
Move-Item "$HOME\Downloads\labels.csv" data\fresh\private\labels.csv
(Get-FileHash data\fresh\private\labels.csv -Algorithm SHA256).Hash.ToLower()
```

The two SHA-256 values must be identical. Then confirm that git ignores the file, and that the doctor sees it:

```powershell
git status --short
uv run python -m showdown.tools.check_commit
uv run python -m showdown.tools.doctor
```

`git status` must not list anything under `data\fresh\private`, and `check_commit` must say `OK`. If the labels change on the Mac afterwards, send the file again and repeat this step. The freeze hashes whatever is on the PC.

## 9. Freeze, then the main run (Phases 4–5; commands finalised then)

The freeze gate is built in Phase 4. Until it exists and passes, the harness refuses `fresh` and `phrasebank`. The planned sequence, all on the PC:

1. `git pull` and `uv sync`, then `uv run python -m showdown.tools.doctor`: all `PASS`, including the private labels and the pinned LM dictionary.
2. The X compliance check: look up every post ID, wipe the text of deleted posts, log the count (D41).
3. The freeze: `uv run python -m showdown.freeze` writes `FREEZE.json`. Commit and push it (step 10).
4. Prevent sleep during the run: `powercfg /change standby-timeout-ac 0`. Restore your usual setting afterwards, e.g. `powercfg /change standby-timeout-ac 30`.
5. The main run, for example:
   ```powershell
   uv run python -m showdown.run --dataset fresh --runs 0,1,2
   uv run python -m showdown.run --dataset phrasebank --runs 0,1,2
   uv run python -m showdown.run --dataset fresh --latency
   ```
   Claude's scored runs go through the Batches API. If a run is interrupted, run the same command again: cached calls are not re-billed, and an unfinished batch is resumed, not resubmitted.
6. Commit and push the predictions, cache and run logs (step 10).

## 10. Committing from the PC

Once only: tell Git who you are, and use your GitHub no-reply address so no personal email lands in the public history. The first `git push` opens a browser window to sign in to GitHub.

```powershell
git config --global user.name "<your name>"
git config --global user.email "<id>+<username>@users.noreply.github.com"
```

Each time:

```powershell
uv run python -m showdown.tools.check_commit
git status --short
git add outputs
git commit -m "Phase 3 smoke run outputs"
git push
```

Add only what that step names: `outputs` after a run, `FREEZE.json` after the freeze. Never use `git add .` or `git add -A`. If `check_commit` prints `STOP`, don't commit: unstage the listed files with `git restore --staged <path>` and tell Claude.
