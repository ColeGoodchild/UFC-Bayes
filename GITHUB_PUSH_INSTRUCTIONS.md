# Publishing this sanitized project snapshot to GitHub

This archive is a clean source snapshot prepared from the supplied project archive. It includes source code, scripts, tests, docs, notebooks, deployment/configuration files, and compact model artifacts. Large local datasets and generated reports remain in the original local archive and are intentionally not included.

From PowerShell, after extracting this archive, run:

```powershell
cd .\ufc-bayes-github-import
git init -b main
git remote add origin https://github.com/ColeGoodchild/UFC-Bayes.git
git add -A
git status --short
git commit -m "Initialize UFC Bayes project"
git push -u origin main
```

Review `git status --short` before committing. The `.gitignore` excludes local data, generated reports, SQLite databases, virtual environments, and caches. Do not add `.env` files or API credentials.
