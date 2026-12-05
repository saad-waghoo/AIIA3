# Publishing the CaptionScope demo on Hugging Face Spaces

This gives you a public link like `https://huggingface.co/spaces/<your-username>/captionscope`
for your resume. It takes about 10 minutes, plus 5–10 minutes for the Space to build.
Everything happens in your web browser except step 1.

## 1. Build the upload folder (on your Mac)

Open Terminal and run these from the project folder:

```bash
cd ~/Downloads/AIIA3-main
.venv/bin/python scripts/export_demo_assets.py
.venv/bin/python scripts/build_space.py
```

The last command prints `built .../dist/space (... files, ... MB)`. That `dist/space`
folder is everything the Space needs: no datasets, no results, nothing private.

## 2. Create the Space (in your browser)

1. Sign in at <https://huggingface.co> (create a free account if you don't have one).
2. Click your profile picture (top right) → **New Space**.
3. Fill in:
   - **Space name:** `captionscope`
   - **License:** leave empty, or pick the one you use for the GitHub repo
   - **Select the Space SDK:** **Gradio**, template **Blank**
   - **Space hardware:** **CPU basic · Free**
   - **Visibility:** **Public** (so the resume link works)
4. Click **Create Space**.

## 3. Upload the files

1. On the new Space page, open the **Files** tab.
2. Click **Contribute → Upload files**.
3. In Finder, open `~/Downloads/AIIA3-main/dist/space`, select **everything inside it**
   (`app.py`, `README.md`, `requirements.txt` and the `captionscope`, `configs`, `src`
   folders) and drag it onto the upload area. Folders keep their structure.
   It replaces the Space's default `README.md`; that is expected.
4. Write a commit message such as `Upload CaptionScope demo` and click **Commit changes to main**.

## 4. Wait for the build

Open the **App** tab. It shows "Building" while it installs PyTorch and the other
packages (5–10 minutes), then "Running". The first photo takes longer because the
models download on first use (about 2 GB); after that, expect several seconds per photo on
the free CPU, or about a second with **Fast mode** on.

If it shows "Runtime error", open **Logs** at the top of the page. The error is
usually near the end.

## 5. Updating it later

Repeat step 1, then upload the changed files again in step 3 (uploading a file
with the same name replaces it).
