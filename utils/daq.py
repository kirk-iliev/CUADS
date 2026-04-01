import csv
import json
import os
import re
import requests
from pathlib import Path
from urllib.parse import urlencode
from datetime import datetime, timedelta
from multiprocessing import Pool
import urllib3
from tqdm import tqdm
from urllib.parse import urljoin
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Base URL for the archiver appliance.
#
# Two environments supported — controlled by the ARCHIVER_BASE_URL env var:
#
#   Production (IOC subnet):
#     The archiver is reachable directly; set ARCHIVER_BASE_URL to the real host.
#     e.g. export ARCHIVER_BASE_URL=https://archiver.als.lbl.gov/archappl_retrieve/data/getData.json
#
#   Local laptop testing (SSH tunnel):
#     Run tunnel.sh first, then leave ARCHIVER_BASE_URL unset (or set to localhost).
#     e.g. ssh -L 8080:archiver-internal:443 user@gateway
#
# Default falls back to localhost tunnel so existing manual workflow is unchanged.

BASE_URL = os.environ.get(
    "ARCHIVER_BASE_URL",
    "https://localhost:8080/archappl_retrieve/data/getData.json",
)

def get_pv(pv_name = 'SR:DCCT', start = datetime.now(), end = None, verbose = False):
	if end == None:
		end = start + timedelta(minutes = 10)

	# Format timestamps: if timezone-aware, use ISO 8601; if naive, add Z suffix
	if start.tzinfo is not None:
		start_str = start.isoformat()
	else:
		start_str = start.isoformat() + "Z"

	if end.tzinfo is not None:
		end_str = end.isoformat()
	else:
		end_str = end.isoformat() + "Z"

	# Construct query parameters
	params = {
	    "pv": pv_name,
	    "from": start_str,
	    "to": end_str,
	    "fetchLatestMetadata": "true",
	}

	# Encode parameters and construct full URL
	full_url = f"{BASE_URL}?{urlencode(params)}"

	# Disable SSL verification if the internal node uses a self-signed cert
	# Bypass any system proxy settings which cause 403s on the control network
	response = requests.get(full_url, verify=False, proxies={"http": None, "https": None})

	if verbose and response.status_code != 200:
		print(f"HTTP {response.status_code} for {pv_name} [{start.isoformat()} – {end.isoformat()}]")

	if response.status_code == 200:
		data = response.json()
	else:
		data = {}
	return data, response.status_code

def get_pv_info(pv_name = 'SR:DCCT'):
    BASE_URL = "https://controls.als.lbl.gov/ChannelFinder/"
    search_url = urljoin(BASE_URL, "resources/channels/")

    params = {'~name': pv_name}  # query
    headers = {'Accept': 'application/json'}

    response = requests.get(search_url, params=params, headers=headers)

    # Debug info
    print("HTTP status:", response.status_code)
    print("Response length:", len(response.text))
    print(response.text)
    '''
    # Check for empty response or failure
    if response.status_code != 200 or not response.text.strip():
        print("No data returned from server or request failed")
        return []

    try:
        channels = response.json()  # parse JSON
        return channels  # this is a list of dicts
    except requests.exceptions.JSONDecodeError:
        print("Server returned invalid JSON")
        return []
	'''


def _pv_to_filename(pv_name):
	"""Sanitize PV name for use as filename."""
	return re.sub(r'[^\w\-.]', '_', pv_name)


def get_pv_names_from_csv(csv_path):
	"""Read CSV and return unique non-empty PV names from the PVName column."""
	csv_path = Path(csv_path)
	pv_names = []
	with open(csv_path, newline='', encoding='utf-8') as f:
		reader = csv.DictReader(f)
		if 'PVName' not in reader.fieldnames:
			raise ValueError(f"CSV must have a 'PVName' column. Found: {reader.fieldnames}")
		for row in reader:
			name = (row.get('PVName') or '').strip()
			if name:
				pv_names.append(name)
	return list(dict.fromkeys(pv_names))  # unique, preserve order


def get_pv_names_from_dir(dir_path):
	"""Scan a directory for CSV files, read PVName from each, return merged unique list."""
	dir_path = Path(dir_path)
	if not dir_path.is_dir():
		raise ValueError(f"Not a directory: {dir_path}")
	pv_names = []
	for csv_file in sorted(dir_path.glob("*.csv")):
		try:
			pv_names.extend(get_pv_names_from_csv(csv_file))
		except ValueError as e:
			# CSV missing PVName column (e.g. wrong format), skip
			continue
	return list(dict.fromkeys(pv_names))  # unique, preserve order


def _has_data(data):
	"""Return True if archiver response contains at least one data point."""
	if not data:
		return False
	if isinstance(data, list):
		return any((s.get("data") or []) for s in data if isinstance(s, dict))
	if isinstance(data, dict):
		return bool(data.get("data"))
	return False


def _normalize_series_list(resp):
	"""Return a list of {meta, data} dicts from one getData response (list or single dict)."""
	if not resp:
		return []
	if isinstance(resp, list):
		return [s for s in resp if isinstance(s, dict) and "data" in s]
	if isinstance(resp, dict) and "data" in resp:
		return [resp]
	return []


def _merge_archiver_responses(responses):
	"""
	Merge multiple archiver getData responses into one.
	Expects each response to be a list of {meta, data} dicts or a single {meta, data} dict.
	Concatenates 'data' arrays and sorts by (secs, nanos). Keeps 'meta' from first response.
	"""
	if not responses:
		return []
	first_series_list = _normalize_series_list(responses[0])
	if not first_series_list:
		return responses[0] if responses else []
	merged = []
	for idx in range(len(first_series_list)):
		all_data = []
		meta = None
		for resp in responses:
			series_list = _normalize_series_list(resp)
			if idx < len(series_list):
				s = series_list[idx]
				all_data.extend(s.get("data") or [])
				if meta is None:
					meta = s.get("meta")
		if meta is not None and all_data:
			all_data.sort(key=lambda p: (p.get("secs", 0), p.get("nanos", 0)))
			merged.append({"meta": meta, "data": all_data})
	return merged if merged else responses[0]


def _snapshot_windows(start, end, interval_hours=1, snapshot_duration_seconds=5):
	"""Yield (window_start, window_end) for a short snapshot at each interval."""
	delta = timedelta(seconds=snapshot_duration_seconds)
	step = timedelta(hours=interval_hours)
	t = start
	while t < end:
		yield t, t + delta
		t += step


def _download_one_pv(args):
	"""
	Download one PV (for use in a process pool). args: (pv_name, start, end, output_dir,
	use_snapshots, snapshot_interval_hours, snapshot_duration_seconds, verbose).
	Returns (pv_name, data) with data=None if written to file or skipped.
	"""
	(
		pv_name, start, end, output_dir, use_snapshots,
		snapshot_interval_hours, snapshot_duration_seconds, verbose,
	) = args
	output_dir = Path(output_dir) if output_dir else None
	out_file = output_dir / f"{_pv_to_filename(pv_name)}.json" if output_dir else None

	if use_snapshots:
		windows = list(_snapshot_windows(
			start, end,
			interval_hours=snapshot_interval_hours,
			snapshot_duration_seconds=snapshot_duration_seconds,
		))
		responses = []
		for w_start, w_end in windows:
			r, status = get_pv(pv_name, start=w_start, end=w_end, verbose=False)
			if status != 200:
				break
			if r:
				responses.append(r)
		data = _merge_archiver_responses(responses) if responses else {}
	else:
		data, status = get_pv(pv_name, start=start, end=end, verbose=False)
		if status != 200:
			data = {}

	if not _has_data(data):
		return (pv_name, None)

	if output_dir is not None:
		with open(out_file, 'w', encoding='utf-8') as f:
			json.dump(data, f, indent=2)
		return (pv_name, None)
	return (pv_name, data)


def download_pvs_from_csv(
	csv_path,
	start=None,
	end=None,
	output_dir=None,
	verbose=False,
	snapshot_interval_hours=None,
	snapshot_duration_seconds=5,
	n_workers=1,
	extra_pv_names=None,
):
	"""
	Download data for all PVs listed in the PVName column of a CSV file.

	Parameters
	----------
	csv_path : str or Path
		Path to the CSV file (e.g. alarm_config.csv).
	start : datetime, optional
		Start time for the archive query. Default: 24 hours ago.
	end : datetime, optional
		End time for the archive query. Default: now.
	output_dir : str or Path, optional
		If set, each PV's data is saved as a JSON file here; otherwise returns a dict.
	verbose : bool
		If True, pass verbose=True to get_pv.
	snapshot_interval_hours : float or int, optional
		If set, download only a short snapshot every N hours (e.g. 1 = 5s every hour).
		Reduces data volume. Use with snapshot_duration_seconds.
	snapshot_duration_seconds : float or int
		Length of each snapshot in seconds when snapshot_interval_hours is set. Default 5.
	n_workers : int
		Number of parallel processes to use. Default 1 (sequential). Use 16 for 16-way parallelism.
	extra_pv_names : list of str, optional
		Additional PV names to download (e.g. ["SR:DCCT"] for beam current). Appended to CSV list.

	Returns
	-------
	dict or None
		If output_dir is None, returns {pv_name: data}. Otherwise saves to files and returns None.
	"""
	csv_path = Path(csv_path)
	if csv_path.is_dir():
		pv_names = get_pv_names_from_dir(csv_path)
	else:
		pv_names = get_pv_names_from_csv(csv_path)
	if end is None:
		end = datetime.now()
	if start is None:
		start = end - timedelta(hours=24)

	use_snapshots = snapshot_interval_hours is not None
	if use_snapshots:
		start = start.replace(minute=0, second=0, microsecond=0)

	if extra_pv_names:
		# Prepend extra PVs so they are downloaded first (e.g. SR:DCCT for beam filter)
		pv_names = list(dict.fromkeys(list(extra_pv_names) + list(pv_names)))
	if not pv_names:
		print("No PV names found in CSV.")
		return {} if output_dir is None else None

	if output_dir is not None:
		output_dir = Path(output_dir)
		output_dir.mkdir(parents=True, exist_ok=True)
		# Only download PVs that don't already have a file
		to_fetch = [
			n for n in pv_names
			if not (output_dir / f"{_pv_to_filename(n)}.json").exists()
		]
	else:
		to_fetch = pv_names

	if not to_fetch:
		return None if output_dir else {}

	job_args = [
		(
			pv_name, start, end, output_dir, use_snapshots,
			snapshot_interval_hours, snapshot_duration_seconds, verbose,
		)
		for pv_name in to_fetch
	]

	if n_workers <= 1:
		# Sequential
		results = {}
		pbar = tqdm(to_fetch, desc="Downloading PVs", unit=" PV")
		for pv_name in pbar:
			pbar.set_description(f"Downloading: {pv_name[:50]}")
			args = (pv_name, start, end, output_dir, use_snapshots,
				snapshot_interval_hours, snapshot_duration_seconds, verbose)
			out_file = output_dir / f"{_pv_to_filename(pv_name)}.json" if output_dir else None
			if use_snapshots:
				windows = list(_snapshot_windows(
					start, end,
					interval_hours=snapshot_interval_hours,
					snapshot_duration_seconds=snapshot_duration_seconds,
				))
				responses = []
				for w_start, w_end in tqdm(windows, desc=pv_name[:20], leave=False):
					r, status = get_pv(pv_name, start=w_start, end=w_end, verbose=False)
					if status != 200:
						if verbose:
							print(f"  {pv_name[:40]}: stopping after HTTP {status}")
						break
					if r:
						responses.append(r)
				data = _merge_archiver_responses(responses) if responses else {}
			else:
				data, status = get_pv(pv_name, start=start, end=end, verbose=verbose)
				if status != 200:
					if output_dir is not None:
						continue
					data = {}
			if not _has_data(data):
				if verbose:
					print(f"  {pv_name[:40]}: skipping (no data)")
				continue
			if output_dir is not None:
				with open(out_file, 'w', encoding='utf-8') as f:
					json.dump(data, f, indent=2)
			else:
				results[pv_name] = data
		return None if output_dir else results

	# Parallel: process pool
	results = {} if output_dir is None else None
	with Pool(n_workers) as pool:
		it = pool.imap_unordered(_download_one_pv, job_args, chunksize=1)
		pbar = tqdm(it, total=len(job_args), desc="Downloading PVs", unit=" PV")
		for pv_name, data in pbar:
			pbar.set_postfix_str(pv_name[:40])
			if data is not None:
				results[pv_name] = data
	return None if output_dir else results


if __name__ == "__main__":
	# Default: download all PVs from the alarm config CSV into data/pv_downloads
	project_root = Path(__file__).resolve().parent.parent
	csv_path = project_root / "data" / "ALS Alarm Setup - alarm_config.csv"
	output_dir = project_root / "data" / "pv_downloads"
	# Last 24 hours
	end = datetime.now()
	start = end - timedelta(hours=24)
	download_pvs_from_csv(csv_path, start=start, end=end, output_dir=output_dir)
	print(f"Done. PV data saved under {output_dir}")
