# Data card | C-MAPSS FD001

NASA's Prognostics Center of Excellence simulated turbofan degradation under one operating condition with one fault mode (high-pressure compressor degradation). The sample represents simulated engines, with no aircraft or personnel identifiers.

The [mirror](https://huggingface.co/datasets/DeveloperMindset123/CMAPSS_Jet_Engine_Simulated_Data) declares Apache-2.0 ([text](DATA-LICENSE.txt)). This is mirror metadata, not an independent NASA licensing determination. Credit A. Saxena and K. Goebel, NASA Ames, Turbofan Engine Degradation Simulation Data Set (2008). Check upstream terms before redistribution.

The snapshot converts whitespace text to compressed numeric arrays without filtering. Each row stores local engine ID, cycle, three operating settings and sensors 1 through 21. Train contains 20,631 observations through failure. Test contains 13,096 observations ending before failure. Each partition has 100 distinct engines. Unit numbers restart in test. Entry i in the 100-row answer file belongs to test engine i (one-based).

[Manifest](../data/processed/manifest.json) records URLs, download dates, shapes and raw SHA-256. The downloader rejects changed bytes. Tests check contiguous cycles and endpoint order. Sensor units are left as supplied. No interpolation or padding is applied.
