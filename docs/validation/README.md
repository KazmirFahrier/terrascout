# Reference simulation evidence

Author: Kazmir Fahrier

These measurements were generated on December 23, 2026 with Python 3.12.3 on Linux using the dependency versions recorded in `reference_summary.json`. The CSVs preserve every run, including incomplete missions and contacts.

The code was committed first, so the summary records that Git revision with `working_tree_dirty: false`. Its `source_sha256` identifies the Python source, and the README check rejects evidence from different source. Merging can give the same source a new revision number; the fingerprint stays the same. Output paths in the summary describe the original run directory; the CSVs are archived here, while the mission illustration is in the parent documentation directory. Fresh CI measurements are retained as workflow artifacts for 14 days.

The default seed 7 mission serviced seven of seven goals in 98 seconds with no contacts. Of one hundred default missions, 99 serviced every goal and one, seed 2, ended in contact with a worker before its first goal. Version 0.2.0 finished 56 of the same hundred missions, with 13 worker contacts.

In seed 2 the worker walks towards the rover, which backs away straight until the orchard boundary stops it. The supervisor also acted in 24 other missions of the suite. The rover backed away in six missions, and five of them finished.

In the larger thirty row experiment, all twenty runs serviced all ten priority goals without a contact, in 226 to 263 seconds. The mean selected pose error was 0.087 m. Version 0.2.0 had 0.064 m, probably because it drove more slowly between corrections. Twenty runs without a contact still allow a true contact rate of up to about 15 percent. These results establish bounded simulation behavior, not a guarantee of collision avoidance or field performance.

To verify the README against this archive, run:

```bash
python docs/update_readme_kpis.py --summary docs/validation/reference_summary.json --check
```
