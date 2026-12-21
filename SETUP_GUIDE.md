# Step-by-step: run it on your Mac, then put it online

## 0. One-time setup
1. **Python 3.10 or newer** (3.13 is fine). Check: `python3 --version`
2. **Git**: `git --version` (if macOS asks to install developer tools, say yes).
3. **Gemini API key (free):** go to https://aistudio.google.com/apikey, sign in with your Google account, click **Create API key**, and copy it.

## 1. Open the project
Open the `traffic-rag` folder in VS Code, then **Terminal → New Terminal**.

## 2. Virtual environment and packages
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
`(venv)` at the start of the prompt means it's active. The install takes 5–10 minutes.
Each new terminal: run `source venv/bin/activate` again.

## 3. Add your API key
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
open -e .streamlit/secrets.toml
```
Replace `your_gemini_key_here` with your key (keep the quotes), save, close.

## 4. Add the PDFs
Put them in the `data/` folder:
- **Motor Vehicles (Amendment) Act, 2019**: from indiacode.nic.in or morth.nic.in.
- **Andhra Pradesh fines list**: if it's a web page, **File → Print → PDF → Save as PDF**.

Open each PDF and try to highlight a sentence. If you can't, it's a scanned image and the app gets no text from it.

## 5. Run it
```bash
streamlit run app.py
```
It opens http://localhost:8501. The first start downloads the embedding model (~90 MB), so wait a minute. Ask "What is the fine for riding without a helmet?" and open **Sources**. Stop with `Ctrl + C`.

## 6. Push to GitHub
Create an empty public repo on github.com, e.g. `traffic-rules-rag-assistant` (no README). Then:
```bash
git init
git add .
git status
```
**Check that `.streamlit/secrets.toml` and `venv/` are NOT listed.** Then:
```bash
git commit -m "Traffic rules RAG assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/traffic-rules-rag-assistant.git
git push -u origin main
```
If git asks for a password, use a GitHub personal access token, not your account password.

## 7. Deploy on Streamlit Community Cloud
1. https://share.streamlit.io → sign in with GitHub.
2. **Create app → Deploy a public app from GitHub**: your repo, branch `main`, file `app.py`.
3. **Advanced settings**: Python **3.12**; in **Secrets** paste
   ```toml
   GOOGLE_API_KEY = "your_real_key"
   ```
4. **Deploy**. The first build takes several minutes. Put the link in the README and CV.

Apps sleep after a few days without visits: open your link the morning of the interview.

## 8. Test and record
Ask 15–20 real questions (helmet, triple riding, drunk driving, no licence, no insurance, overspeeding, juvenile driving, phone while driving, red-light jumping, plus one question NOT in the docs). Mark each correct / partial / wrong in the README table. That count is the [N] on your CV.

## Common errors
| Error | Fix |
|---|---|
| `GOOGLE_API_KEY is missing` | Check `.streamlit/secrets.toml` exists and the key is in quotes |
| `No PDFs found` | PDFs must be directly in `data/` and end in `.pdf` |
| `429` / `RESOURCE_EXHAUSTED` | Free-tier limit; wait, or set `GEMINI_MODEL = "gemini-3.5-flash-lite"` in secrets |
| `404 model not found` | Set `GEMINI_MODEL` to a current model from ai.google.dev/gemini-api/docs/models |
| `ModuleNotFoundError` | Run `source venv/bin/activate` first, then `pip install -r requirements.txt` |
| Every answer is "I don't know" | The PDF is probably scanned; check you can select its text |
