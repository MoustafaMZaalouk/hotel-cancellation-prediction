# Hotel Booking Cancellation Prediction

Predicts whether a hotel booking will be cancelled, using booking details known at reservation time. Compares logistic regression and gradient boosting with a time-based split: train on bookings arriving before 2017, test on bookings arriving in 2017.

*AI-assisted educational project.* Every number below comes from running `hotel.py` (seed 42).

## Data and credit
"Hotel booking demand datasets", Nuno Antonio, Ana de Almeida and Luis Nunes, Data in Brief 22 (2019) 41-49, https://doi.org/10.1016/j.dib.2018.11.126. 119,390 bookings from a resort hotel and a city hotel in Portugal, arrivals from July 2015 to August 2017. The Data in Brief article carries the statement "open access article under the CC BY license (http://creativecommons.org/licenses/by/4.0/)" (read in the authors' copy at the ISCTE-IUL repository, https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content). The publisher page itself could not be opened by my tools. Reuse requires attribution to the authors. The CSV is not included in this repo: download `hotel_bookings.csv` (for example from the Kaggle "Hotel booking demand" dataset or TidyTuesday 2020-02-11) and place it next to `hotel.py`.

## Method
- Target: `is_canceled`.
- Removed `reservation_status` and `reservation_status_date` (they reveal the outcome) and `assigned_room_type` (assigned at or after check-in).
- Rare agents and countries (fewer than 100 bookings) grouped as "other". Added total nights; company turned into a yes/no flag.
- Split by arrival year: 78,703 training bookings (2015-2016) and 40,687 test bookings (2017). Cancellation rate 36.2% in training and 38.7% in test.
- Models: logistic regression (one-hot + scaling) and histogram gradient boosting, default settings, threshold 0.5, no tuning.

## Results on the 2017 test set
| Model | ROC AUC | PR AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Majority class | 0.500 | n/a | 0.613 | n/a | 0.000 | n/a |
| Logistic regression | 0.875 | 0.830 | 0.788 | 0.705 | 0.778 | 0.740 |
| Gradient boosting | 0.889 | 0.847 | 0.801 | 0.824 | 0.617 | 0.706 |

Gradient boosting ranks bookings better (higher AUC) and is more precise, but at threshold 0.5 it misses more cancellations than logistic regression. The best threshold depends on the cost of an empty room versus an overbooked one, which is not modelled here. Full output in `results.json`.

## Limitations
- Only two Portuguese hotels, 2015-2017. Results may not carry over to other hotels or years.
- `deposit_type` is suspicious in this data: bookings marked "Non Refund" were cancelled 99.4% of the time (share by deposit type is in `results.json`). That pattern is odd and may reflect how the data was recorded, so the model leans on it.
- `booking_changes`, `days_in_waiting_list` and similar fields may be updated after booking, so some leakage of later information is possible.
- Duplicate rows were left in. One run, default hyperparameters, no confidence intervals.

## Run
```
pip install -r requirements.txt
python hotel.py hotel_bookings.csv
```
