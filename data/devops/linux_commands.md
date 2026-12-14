# Linux Commands for DevOps

Linux is the base of most cloud servers and containers. These commands are
safe to explore on a test machine. Commands that change or delete data are
marked clearly.

## Where am I?

```bash
pwd                 # print the current directory
ls -la              # list files, including hidden files, with details
cd /var/log         # change directory
cd ..               # go up one level
```

## Look at files

```bash
cat notes.txt           # print the whole file
less /var/log/syslog    # read a file page by page, q to quit
head -n 20 file.txt     # first 20 lines
tail -n 20 file.txt     # last 20 lines
tail -f app.log         # follow a log file as it grows, Ctrl+C to stop
wc -l file.txt          # count lines
```

## Find files and text

```bash
find /etc -name "*.conf"        # find files by name
find . -type f -mtime -1        # files changed in the last day
grep -rn "timeout" ./src        # search text, with line numbers
grep -i "error" app.log         # case-insensitive search
```

`grep -r` on a big folder can be slow. Use it on one project folder, not on
`/`.

## Permissions

Every file has an owner, a group and a permission mode.

```bash
ls -l script.sh             # show permissions
chmod +x script.sh          # make a script executable
chmod 640 config.env        # owner read/write, group read
chown app:app /srv/app      # change owner and group (needs root)
```

Permission numbers are read=4, write=2, execute=1. The three digits are for
owner, group and others. Use `600` for secrets.

## Processes

```bash
ps aux                      # list all processes
top                         # live process view, q to quit
pgrep -af python            # find processes by name
kill 12345                  # ask process 12345 to stop
kill -9 12345               # force stop, use only if needed
```

## Services with systemd

```bash
systemctl status nginx      # show service state
sudo systemctl restart nginx
journalctl -u nginx -n 50   # last 50 log lines of the service
journalctl -u nginx -f      # follow the service log
```

Never restart a production service just to test a command. Use a container or
a test machine.

## Disk and memory

```bash
df -h                       # free space per filesystem
du -sh /var/log             # size of one directory
free -h                     # memory usage
```

## Network

```bash
ip addr                     # IP addresses of this machine
ss -tulpn                   # listening ports
ping -c 4 example.com       # four test packets
curl -I https://example.com # show only response headers
```

`curl` and `ping` only send requests. They do not change the server.

## Archives

```bash
tar -czf backup.tar.gz ./data   # create a compressed archive
tar -tzf backup.tar.gz          # list the archive contents
tar -xzf backup.tar.gz          # extract the archive
```

## Package management

```bash
# Debian and Ubuntu
sudo apt update
sudo apt install nginx

# Red Hat, Fedora and Amazon Linux
sudo dnf install nginx
```

`apt update` only refreshes the package list. `apt install` changes the system.

## Useful habits

- Quote paths that contain spaces: `cd "my folder"`.
- Check the command before you run it with `sudo`.
- Use `--dry-run` when a tool offers it.
- Read the manual page: `man ls`.
