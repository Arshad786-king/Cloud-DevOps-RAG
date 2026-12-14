# Git and GitHub

Git is a distributed version control system. It records the history of your
files. GitHub hosts Git repositories and adds collaboration tools.

## First configuration

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main

git config --list          # show the current configuration
```

## Create a repository

```bash
git init                   # start a repository in the current folder
git status                 # show changed and staged files
git add .                  # stage all changes
git commit -m "Initial commit"
```

One commit should describe one logical change. Write the message in the
imperative: "Add retry to upload job", not "Added retries".

## The three areas

1. **Working tree** - the files on disk.
2. **Staging area** - changes prepared for the next commit.
3. **Repository** - committed history.

```bash
git diff                   # working tree vs staging area
git diff --staged          # staging area vs last commit
git add file.py            # stage one file
git restore file.py        # discard changes in the working tree
```

`git restore` deletes uncommitted changes. Use `git stash` if you may need the
changes later.

## History

```bash
git log --oneline --graph --all    # compact history graph
git show HEAD                      # details of the last commit
git blame file.py                  # who changed each line
git diff main..feature             # difference between two branches
```

## Branches

```bash
git switch -c feature/login        # create and switch to a branch
git switch main                    # go back to main
git branch -a                      # list local and remote branches
git merge feature/login            # merge the branch into the current one
git branch -d feature/login        # delete a merged branch
```

Keep branches short-lived. Merge small changes often to reduce conflicts.

## Remotes and GitHub

```bash
git remote add origin git@github.com:user/repo.git
git remote -v
git fetch origin                   # download changes, do not merge
git pull --rebase origin main      # fetch and replay your commits on top
git push -u origin main            # first push of a branch
git push                           # later pushes
```

Use SSH keys or a personal access token. Never put a token in a command that
you paste into a shared document.

## Pull requests

A pull request (PR) asks to merge one branch into another. A good PR:

- has a short title and a clear description of the change;
- is small enough to review in one sitting;
- passes CI checks;
- includes tests for new behaviour.

Reviewers can comment on lines. Fix the comments with new commits. The PR
updates automatically.

## Conflicts

A conflict happens when two branches change the same lines.

```bash
git status                 # lists conflicted files
# open each file, keep the correct lines, remove the markers
git add file.py
git commit
```

Conflict markers look like `<<<<<<<`, `=======` and `>>>>>>>`. Remove all of
them before you commit.

## Good practices

- Commit early and often, but keep each commit meaningful.
- Never commit secrets, `.env` files or large binaries.
- Add a `.gitignore` before the first commit.
- Use tags for releases: `git tag -a v1.0.0 -m "First release"`.
- Read `git status` before every commit.
