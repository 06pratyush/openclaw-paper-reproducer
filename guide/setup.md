# Setup guide

The short version is in the [README](../README.md#set-up). This page is for everything around it.

- [Windows, step by step](#windows-step-by-step)
- [What the installer does](#what-the-installer-does)
- [Without the installer](#without-the-installer)
- [Which model for which GPU](#which-model-for-which-gpu)
- [Telegram](#telegram-optional)
- [Settings, updates, and removing it](#settings)

## Windows, step by step

1. **WSL2 with Ubuntu.** In PowerShell as administrator, run `wsl --install -d Ubuntu`. Restart, open Ubuntu, and choose a user name. [Microsoft's guide](https://learn.microsoft.com/windows/wsl/install)
2. **The NVIDIA driver, in Windows.** Do not install one inside Ubuntu, because WSL uses the one from Windows. [NVIDIA's guide](https://docs.nvidia.com/cuda/wsl-user-guide/)
3. **Docker, inside Ubuntu.** First [Docker Engine](https://docs.docker.com/engine/install/ubuntu/), then the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
4. **Ollama, inside Ubuntu.** `curl -fsSL https://ollama.com/install.sh | sh`
5. **This project, inside Ubuntu.** Follow the [README](../README.md#set-up). Clone into your Linux home folder: OpenClaw refuses to load plugins from `/mnt/c`.

Two things that surprise people:

- **Disk space counts on your Windows drive.** Ubuntu says that it has up to 1 TB, but it lives in a file on that drive. When the drive is full, WSL stops.
- **Pasting.** In the old Windows console, paste with a right-click, because Ctrl+V does nothing there. In Windows Terminal, Ctrl+V works.

## What the installer does

1. It checks your computer. To see that list at any time, run `PYTHONPATH=harness python3 -m repro check`. For the GPU, it starts an empty container and asks it for the card, because that is what each experiment needs.
2. It downloads Node 26 and OpenClaw 2026.12.17 to `~/.paper-reproducer/tools`, about 1 GB.
3. If Ollama has none of the [models for your GPU](#which-model-for-which-gpu), it downloads the best one. Then it loads the model, makes sure that all of it is on the GPU, and writes OpenClaw's config to `~/.paper-reproducer/openclaw`.

Your own `~/.openclaw` is never touched. You can run the installer again whenever something has changed, such as your GPU.

## Without the installer

If you prefer to do it by hand, with a Node 26 of your own:

```bash
npm install -g openclaw@2026.12.17 --allow-scripts=openclaw
ollama pull qwen3.5:4b                          # or another model from the table below
PYTHONPATH=harness python3 -m repro doctor      # shows the GPU, driver, Docker and Ollama
PYTHONPATH=harness python3 -m repro setup       # picks the best model that fits, and writes the config
bash openclaw/run.sh chat
```

## Which model for which GPU

| GPU memory | Model | Context |
| --- | --- | --- |
| 6 GB | `qwen3.5:4b` | 16K |
| 8 GB | `qwen3.5:4b` | 32K |
| 10 GB | `qwen3.5:9b` | 16K |
| 12 to 16 GB | `qwen3.5:9b` | 32K |
| 24 GB | `qwen3.6:27b` | 32K |
| 32 GB and up | `qwen3.6:35b` | 32K |

**Only the 8 GB row was run on a real card of that size.** Setup checks the choice on yours, and steps down if part of the model does not fit. If you have another card, [tell us how it went](https://github.com/06pratyush/openclaw-paper-reproducer/issues/new?template=paper-report.yml).

## Telegram (optional)

Create a bot with [@BotFather](https://t.me/BotFather). Then:

```bash
cp .env.example .env                            # fill in the bot token and your own numeric user ID
PYTHONPATH=harness python3 -m repro setup       # should now say "telegram": "on"
bash openclaw/run.sh gateway run
```

Write to your bot as you would in the chat. Questions arrive there with buttons, and an edit is shown as a diff. Only your account can use the bot or approve anything, and the token stays in `.env`.

This was tested against a stand-in for Telegram's server, with messages and button presses from the owner and from a stranger, but not yet with a real bot.

## Settings

Put a setting in front of the command that starts the chat, such as `REPRO_RUN_MINUTES=60 bash openclaw/run.sh chat`.

- `REPRO_RUN_MINUTES`: how long one run of a paper from a link may take. The default is 30, and 60 is the most.
- `REPRO_OLLAMA_URL`: where Ollama answers, if not at `http://127.0.0.1:11434`. The installer needs it too.
- `REPRO_HOME`: where runs and config are kept, if not in `~/.paper-reproducer`. The installer needs it too.

### From a script

For a prepared paper, auto mode asks nothing, so it also works without the chat. Keep `bash openclaw/run.sh gateway run` running in one terminal, and in another:

```bash
bash openclaw/run.sh agent --agent lead --message "Reproduce sgc in auto mode."
```

### Update

```bash
cd ~/openclaw-paper-reproducer && git pull && bash install.sh
```

Then close the chat with `/exit` and start it again.

### Remove it

The papers' images take most of the space, 11 GB and more. This deletes them:

```bash
docker images --format '{{.Repository}}:{{.Tag}}' paper-reproducer | xargs -r docker rmi
```

And this deletes the rest, **including all your runs and reports**:

```bash
rm -rf ~/.paper-reproducer ~/openclaw-paper-reproducer
```
