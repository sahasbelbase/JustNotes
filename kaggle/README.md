# Just Notes — Kaggle GPU Voice Server

Zero-shot voice cloning in your own voice using **OmniVoice** on a free Kaggle GPU.

### Why Kaggle?
- **0 MB extra disk space** on your Mac (saves ~5.1 GB of models and PyTorch libraries).
- Fast generation on Kaggle's free NVIDIA T4 / P100 GPUs.
- Privacy preserved: audio stays strictly between your Mac and your private Kaggle session.

---

### Quick Start (3 Steps)

1. **Open Kaggle**:
   - Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
   - In the right-hand panel under **Notebook options**:
     - **Accelerator**: select **GPU T4 x2** (or **GPU P100**).
     - **Internet**: switch to **On**.

2. **Upload or Paste**:
   - File -> Upload Notebook -> select `kaggle/kaggle_voice_server.ipynb` from this folder.
   - Alternatively, copy the code from `kaggle/server.py` or the notebook cells.

3. **Run & Connect**:
   - Click **Run All**.
   - Look for the printed URL in the output:
     ```
     🎉 YOUR JUST NOTES KAGGLE VOICE SERVER IS RUNNING:
     👉 https://xxxx.trycloudflare.com
     ```
   - Paste that URL into **Just Notes** -> **My voice** -> **Server URL**.
   - Click **Test Connection** (turns green: "Online (CUDA)"), then click **Speak text**!

