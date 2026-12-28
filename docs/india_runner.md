# Run the daily forecast from India (for Delhi SLDC data)

delhisldc.org only answers Indian IP addresses, so the daily workflow runs on a small server in
Mumbai registered as a GitHub self-hosted runner. Once it's set up, `daily-forecast.yml` runs there
every day and also reads SLDC (`pipeline/sldc_daily.py`).

## 1. Create the server (about 10 minutes)

Any Linux server in an Indian region works. The cheapest options:

* **AWS Lightsail**, region *Mumbai (ap-south-1)*, Ubuntu 24.04, the smallest plan with 1 GB RAM (a few dollars a month).
* **Oracle Cloud Free Tier**, home region *India West (Mumbai)* or *India South (Hyderabad)*, an Always Free
  Ubuntu instance (free, but sign-up can be slow).

Use at least 1 GB of RAM (LightGBM trains on it daily) and 20 GB of disk.

Then connect to it over SSH and run:

```bash
sudo apt-get update && sudo apt-get install -y git curl unzip build-essential
curl -s https://ipinfo.io/country   # must print IN
curl -s -o /dev/null -w "%{http_code}\n" https://www.delhisldc.org/   # should print 200
```

## 2. Register it as a GitHub runner (5 minutes)

1. On GitHub: **Load-Forecasting → Settings → Actions → Runners → New self-hosted runner → Linux**.
2. Run the download and `./config.sh` commands GitHub shows, on the server. When `config.sh` asks for
   **labels**, type `india`. Accept the defaults for everything else.
3. Install it as a service so it survives reboots:
   ```bash
   sudo ./svc.sh install && sudo ./svc.sh start
   ```
   The runner should now show as **Idle** on the Runners page.

## 3. Point the daily workflow at it (1 minute)

**Settings → Secrets and variables → Actions → Variables → New repository variable**:
name `FORECAST_RUNNER`, value `india`.

To go back to GitHub's own servers (no SLDC), delete the variable.

## 4. Keep it safe

The repository is public, and GitHub warns that a pull request from a fork could edit a workflow to
run code on a self-hosted runner. So:

* Only `daily-forecast` uses this server, and it runs only on its schedule or when you click Run workflow,
  never on pull requests. Every other workflow runs on GitHub's servers.
* Set **Settings → Actions → General → Approval for running fork pull request workflows from contributors →
  "Require approval for all external contributors"** (on older pages: "all outside collaborators"). Then no
  one else's pull request can start any workflow until you approve it, so check any workflow change in a
  stranger's pull request before you click Approve.
* Keep nothing secret on the server: it needs no keys beyond the runner's own registration.

## 5. Check it

After PR 1 is merged: **Actions → daily-forecast → Run workflow**. The first run scrapes the last 90 days
(a few minutes), writes `data/sldc/daily.csv`, and prints `agreement with Grid-India` (days compared,
median ratio and the error after rescaling). Later runs read the last 10 days.
