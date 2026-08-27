# Data

## Raw data

The replication data for this paper is deposited at:

> AEA Data and Code Repository  
> DOI: 10.3886/E[ICPSR-ID]  
> Citation: [Authors]. (2026). "Replication data for: What is newsworthy?
> Theory and Evidence." *American Economic Review: Insights* 8(3): 354-73.

To obtain the data:

1. Download the replication archive from the AEA OpenICPSR repository
2. Place the main event-level dataset as `data/raw/events.csv`
3. Run the master script: `python code/00_master.py`

## Expected file format

`data/raw/events.csv` should contain one row per event with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `event_id` | integer | Unique event identifier |
| `period` | integer | Time period (e.g., week number) |
| `category` | string | Event type (disaster, crime, politics, …) |
| `magnitude` | float | Event magnitude (casualties, dollar value, etc.) |
| `log_magnitude` | float | Log of magnitude |
| `surprise` | float | Deviation from category-period prior |
| `proximity` | float | Geographic/cultural distance to outlet (0=close) |
| `stakes` | float | Ex-ante importance of event domain |
| `log_supply` | float | Log of competing events in same period |
| `covered` | integer | Binary: 1 if event received news coverage |

## Demonstration data

If `data/raw/events.csv` is not present, running `python code/02_data.py`
will generate a synthetic demonstration dataset with the same statistical
properties as the original data. This allows verifying that the code runs
end-to-end before obtaining the restricted replication data.
