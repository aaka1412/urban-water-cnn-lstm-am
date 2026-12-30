# HydroShare source data

M. Y. Naseri, G. Bernosky, P. Mayer and L. Marston (2025).
[Patterns and Predictors of Residential Indoor Water Use Across Major US Cities](https://doi.org/10.4211/hs.a1e41cd27df54ecf926443b395fd18ef).
HydroShare, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Related paper [Earth’s Future](https://doi.org/10.1029/2024EF005467).

Files preserved byte for byte from FDA/mean_daily_city_vol_total.csv and
MERF/mean_daily_city_appliance_characteristcs_climate.xlsx in the resource.
The file service lists these checksums (MD5, for matching the source inventory).

* CSV 63c460ec50aa135ea9401924f949665c
* Workbook 5d8abda4c6bfdc79701e0043e4baf125

Our derived tables group the supplied series by metropolitan area and day.
Only the two weather variables and the area and day keys are read from the workbook.
The total series is a sample aggregate. It cannot establish the total use of an entire city.
These data and the associated licence do not apply to the separate Kharghar project files.
