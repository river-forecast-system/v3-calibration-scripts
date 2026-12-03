# Fitted equations

Generated from every `fits/*/best.json`. Losses compare only within one gauge set and loss
definition: the first three fits scored every gauge with lag and 1 - correlation, the later ones only the gauges
named, with the mean absolute lag in days.

## 2000-2003_5coef_celerity-0.3-1.25

Scored 2000-01-01 to 2004-01-01, all gauges, loss 2.8037 against the baseline 2.9967.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.3 * (1.25 / 0.3) ** sigmoid(z) m/s    k = length / celerity
  z = -1.4627 +2.5130 * a
  x = 0.05 + 0.4 * (1 + tanh(w)) / 2
  w = +0.8426 +0.1953 * a +0.9822 * l
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.308    0.392    0.864    1.202    1.246    1.250
    x             0.364    0.387    0.405    0.419    0.428    0.435
```

## 2000-2003_grid15_2coef_gauges-1000km2

Scored 2000-01-01 to 2004-01-01, 2790 gauges, loss 1.2910 against the baseline 1.7006.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = -1.0000 +3.2857 * a
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.154    0.265    1.028    1.240    1.250    1.250
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## 2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r

Fitted one band of drainage area at a time, from the smallest up:

```
  stage 1: gauges [100.0, 1000.0] km2 (3421), loss 1.0681 against the baseline 1.0742
  stage 2: gauges [1000.0, 10000.0] km2 (2065), loss 1.3618 against the baseline 1.5504
  stage 3: gauges [10000.0, 100000.0] km2 (655), loss 2.0807 against the baseline 3.1541
  stage 4: gauges [100000.0, None] km2 (70), loss 4.5810 against the baseline 4.7799
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, 'incremental': 0.9241211013289486, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824}

```
  celerity in m/s, held within 0.15 to 1.1; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.450
    10 to 1,000 km2: c = 0.450 +0.050 * log10(area / 10 km2)
    1,000 to 10,000 km2: c = 0.550 +0.550 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.100 +0.000 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 1.100 -0.750 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.350
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.450    0.500    0.550    1.100    1.100    0.350
    k of 5 km, h        3.09     2.78     2.53     1.26     1.26     3.97
```

## 2000-2003_search_10knots_0.05-2.5

Fitted by coordinate descent, 6211 gauges, loss 0.9707 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5_loss-lag-plus-1-minus-r': 0.8955582845350436}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_lake

Fitted by coordinate descent, 6211 gauges, loss 0.9696 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_lake': 0.8898818402295686, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    lake multiplies celerity (times, after the bounds): lake 0.020
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_lake_loss-lag-plus-1-minus-r

Fitted by coordinate descent, 6211 gauges, loss 1.2967 against the baseline 1.4936.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_lake': 0.8982160585653394, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5': 0.8955582845350436}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.450
    10 to 100 km2: c = 0.450 +0.050 * log10(area / 10 km2)
    100 to 300 km2: c = 0.500 -0.102 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 -0.427 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.736 +0.888 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    lake multiplies celerity (times, after the bounds): lake 0.020
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.450    0.500    0.940    1.201    0.451    0.350
    k of 5 km, h        3.09     2.78     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_loss-lag-plus-1-minus-r

Fitted by coordinate descent, 6211 gauges, loss 1.2985 against the baseline 1.4936.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5': 0.8955582845350436, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1': 0.9241211013289486}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.450
    10 to 100 km2: c = 0.450 +0.050 * log10(area / 10 km2)
    100 to 300 km2: c = 0.500 -0.102 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.450    0.500    0.940    1.201    0.451    0.350
    k of 5 km, h        3.09     2.78     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_region

Fitted by coordinate descent, 6211 gauges, loss 0.9464 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_region': 0.8756444215380277, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    region multiplies celerity (times, before the bounds): 1020000010 1.000, 1020011530 0.707, 1020018110 1.000, 1020021940 0.500, 1020027430 1.000, 1020034170 1.000, 1020035180 1.000, 1020040190 1.000, 2020000010 0.891, 2020003440 0.891, 2020018240 1.000, 2020024230 0.630, 2020033490 1.000, 2020065840 1.000, 2020071190 1.000, 3020000010 1.000, 3020003790 1.000, 3020008670 1.000, 3020024310 1.000, 4020000010 1.000, 4020006940 1.000, 4020015090 1.414, 4020024190 1.000, 4020034510 1.122, 4020050220 1.000, 5020000010 1.000, 5020015660 1.000, 5020037270 1.000, 5020049720 1.414, 5020082270 0.891, 6020000010 0.794, 6020006540 0.891, 6020008320 1.000, 6020014330 1.122, 6020017370 1.000, 6020021870 1.587, 6020029280 0.891, 7020000010 1.414, 7020014250 0.794, 7020021430 0.707, 7020024600 1.260, 7020038340 1.122, 7020046750 1.000, 7020047840 1.000, 7020065090 1.000, 8020000010 1.000, 8020008900 1.000
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_region-40gauges-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9506 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_region-40gauges-lake': 0.8862176909393175, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2000-2003_search_10knots_0.05-2.5_region-size-lake': 0.8743605521378857}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +1.570 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 1.201 -1.627 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    region multiplies celerity (times, before the bounds): 1020000010 1.000, 1020011530 0.707, 1020018110 1.000, 1020021940 1.000, 1020027430 1.000, 1020034170 1.000, 1020035180 1.000, 1020040190 1.000, 2020000010 0.891, 2020003440 0.891, 2020018240 1.000, 2020024230 1.000, 2020033490 1.000, 2020065840 1.000, 2020071190 1.000, 3020000010 1.000, 3020003790 1.000, 3020008670 1.000, 3020024310 1.000, 4020000010 1.000, 4020006940 1.000, 4020015090 1.000, 4020024190 1.000, 4020034510 1.122, 4020050220 1.000, 5020000010 1.000, 5020015660 1.000, 5020037270 1.000, 5020049720 1.414, 5020082270 1.000, 6020000010 0.794, 6020006540 0.891, 6020008320 0.891, 6020014330 1.122, 6020017370 1.000, 6020021870 1.587, 6020029280 0.891, 7020000010 1.414, 7020014250 0.794, 7020021430 0.707, 7020024600 1.260, 7020038340 1.122, 7020046750 1.000, 7020047840 1.000, 7020065090 1.000, 8020000010 1.000, 8020008900 1.000
    lake multiplies celerity (times, after the bounds): lake 0.016
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_region-climate-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9438 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2000-2003_search_10knots_0.05-2.5_region': 0.8756444215380277}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    region multiplies celerity (times, before the bounds): 1020000010 1.000, 1020011530 0.707, 1020018110 1.000, 1020021940 0.500, 1020027430 1.000, 1020034170 1.000, 1020035180 1.000, 1020040190 1.000, 2020000010 0.891, 2020003440 0.891, 2020018240 1.000, 2020024230 0.630, 2020033490 1.000, 2020065840 1.000, 2020071190 1.000, 3020000010 1.000, 3020003790 1.000, 3020008670 1.000, 3020024310 1.000, 4020000010 1.000, 4020006940 1.000, 4020015090 1.414, 4020024190 1.000, 4020034510 1.122, 4020050220 1.000, 5020000010 1.000, 5020015660 1.000, 5020037270 1.000, 5020049720 1.414, 5020082270 0.891, 6020000010 0.794, 6020006540 0.891, 6020008320 1.000, 6020014330 1.122, 6020017370 1.000, 6020021870 1.587, 6020029280 0.891, 7020000010 1.414, 7020014250 0.794, 7020021430 0.707, 7020024600 1.260, 7020038340 1.122, 7020046750 1.000, 7020047840 1.000, 7020065090 1.000, 8020000010 1.000, 8020008900 1.000
    climate multiplies celerity (times, before the bounds): tropical 1.000, temperate 1.000, boreal 1.000
    lake multiplies celerity (times, after the bounds): lake 0.020
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_10knots_0.05-2.5_region-size-40gauges-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9506 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_region-size-40gauges-lake': 0.8767425735549228, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2000-2003_search_10knots_0.05-2.5_region-size-lake': 0.8743605521378857, '2000-2003_search_10knots_0.05-2.5_region-40gauges-lake': 0.8862176909393175}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.556 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.451
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.794, 1020011530|larger 1.000, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 1.000, 1020021940|larger 1.000, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.891, 2020000010|larger 1.000, 2020003440|smaller 0.794, 2020003440|larger 1.000, 2020018240|smaller 1.000, 2020018240|larger 1.000, 2020024230|smaller 1.000, 2020024230|larger 1.000, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.000, 4020015090|larger 1.000, 4020024190|smaller 0.794, 4020024190|larger 3.175, 4020034510|smaller 1.122, 4020034510|larger 1.000, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.414, 5020049720|larger 1.000, 5020082270|smaller 1.000, 5020082270|larger 1.000, 6020000010|smaller 1.260, 6020000010|larger 1.000, 6020006540|smaller 1.000, 6020006540|larger 0.794, 6020008320|smaller 0.891, 6020008320|larger 1.260, 6020014330|smaller 1.122, 6020014330|larger 0.891, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.000, 6020029280|smaller 0.794, 6020029280|larger 1.000, 7020000010|smaller 1.414, 7020000010|larger 1.122, 7020014250|smaller 0.794, 7020014250|larger 1.000, 7020021430|smaller 0.707, 7020021430|larger 1.000, 7020024600|smaller 1.260, 7020024600|larger 1.000, 7020038340|smaller 1.122, 7020038340|larger 1.000, 7020046750|smaller 1.000, 7020046750|larger 0.707, 7020047840|smaller 1.122, 7020047840|larger 1.000, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.451
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.08
```

## 2000-2003_search_10knots_0.05-2.5_region-size-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9353 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_10knots_0.05-2.5_region-size-lake': 0.8743605521378857, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.223 * log10(area / 10 km2)
    100 to 300 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    300 to 1,000 km2: c = 0.451 +0.935 * log10(area / 300 km2)
    1,000 to 3,000 km2: c = 0.940 +0.000 * log10(area / 1,000 km2)
    3,000 to 10,000 km2: c = 0.940 +0.498 * log10(area / 3,000 km2)
    10,000 to 30,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    30,000 to 100,000 km2: c = 1.533 -2.069 * log10(area / 30,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.609 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.742 -0.750 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.707, 1020011530|larger 0.517, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.500, 1020021940|larger 0.500, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.891, 2020000010|larger 5.858, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.000, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.936, 4020024190|smaller 0.855, 4020024190|larger 3.000, 4020034510|smaller 1.122, 4020034510|larger 1.122, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.414, 5020049720|larger 1.414, 5020082270|smaller 0.891, 5020082270|larger 0.891, 6020000010|smaller 1.271, 6020000010|larger 0.580, 6020006540|smaller 1.042, 6020006540|larger 0.891, 6020008320|smaller 1.000, 6020008320|larger 1.369, 6020014330|smaller 1.122, 6020014330|larger 1.122, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.587, 6020029280|smaller 0.891, 6020029280|larger 0.891, 7020000010|smaller 1.414, 7020000010|larger 1.033, 7020014250|smaller 0.794, 7020014250|larger 1.271, 7020021430|smaller 0.707, 7020021430|larger 0.707, 7020024600|smaller 1.260, 7020024600|larger 1.260, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.000, 7020046750|larger 0.731, 7020047840|smaller 1.000, 7020047840|larger 1.170, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.020
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h        3.93     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_14knots_0.03-3.0

Fitted by coordinate descent, 6211 gauges, loss 0.9697 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_14knots_0.03-3.0': 0.8937576811415203, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_incremental_cap-1.1_loss-lag-plus-1-minus-r': 0.9241211013289486, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947}

```
  celerity in m/s, held within 0.03 to 3; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.095
    10 to 30 km2: c = 0.095 +0.765 * log10(area / 10 km2)
    30 to 100 km2: c = 0.460 +0.223 * log10(area / 30 km2)
    100 to 200 km2: c = 0.577 -0.262 * log10(area / 100 km2)
    200 to 500 km2: c = 0.498 +0.405 * log10(area / 200 km2)
    500 to 1,000 km2: c = 0.659 +0.935 * log10(area / 500 km2)
    1,000 to 2,000 km2: c = 0.940 -0.760 * log10(area / 1,000 km2)
    2,000 to 5,000 km2: c = 0.711 +0.596 * log10(area / 2,000 km2)
    5,000 to 10,000 km2: c = 0.949 +0.837 * log10(area / 5,000 km2)
    10,000 to 20,000 km2: c = 1.201 +0.697 * log10(area / 10,000 km2)
    20,000 to 50,000 km2: c = 1.410 -0.845 * log10(area / 20,000 km2)
    50,000 to 100,000 km2: c = 1.074 -2.069 * log10(area / 50,000 km2)
    100,000 to 300,000 km2: c = 0.451 +0.545 * log10(area / 100,000 km2)
    300,000 to 1,000,000 km2: c = 0.711 -0.691 * log10(area / 300,000 km2)
    area > 1,000,000 km2: c = 0.350
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.095    0.577    0.940    1.201    0.451    0.350
    k of 5 km, h       14.64     2.41     1.48     1.16     3.08     3.97
```

## 2000-2003_search_6knots_0.05-2.5_finegrid_region-3sizes-split1000-10000-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9224 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_finegrid_region-3sizes-split1000-10000-lake': 0.8655734585810796, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_6knots_0.05-2.5_region-size-split1000-lake': 0.8647836725364957, '2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake': 0.8638354502405925, '2000-2003_search_6knots_0.05-2.5_finegrid_region-3sizes-split300-3000-lake': 0.8717841735046348}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.577
    10 to 100 km2: c = 0.577 -0.147 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.430 +0.306 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.654 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.390 -0.654 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.306 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.430
    region_size multiplies celerity (times, before the bounds): 1020000010|below1000 1.000, 1020000010|1000to10000 1.000, 1020000010|above10000 1.000, 1020011530|below1000 0.478, 1020011530|1000to10000 1.225, 1020011530|above10000 0.478, 1020018110|below1000 1.000, 1020018110|1000to10000 1.000, 1020018110|above10000 1.000, 1020021940|below1000 0.462, 1020021940|1000to10000 0.462, 1020021940|above10000 0.462, 1020027430|below1000 1.000, 1020027430|1000to10000 1.000, 1020027430|above10000 1.000, 1020034170|below1000 1.000, 1020034170|1000to10000 1.000, 1020034170|above10000 1.000, 1020035180|below1000 1.000, 1020035180|1000to10000 1.000, 1020035180|above10000 1.000, 1020040190|below1000 1.000, 1020040190|1000to10000 1.000, 1020040190|above10000 1.000, 2020000010|below1000 0.824, 2020000010|1000to10000 1.319, 2020000010|above10000 3.957, 2020003440|below1000 0.704, 2020003440|1000to10000 1.319, 2020003440|above10000 1.127, 2020018240|below1000 1.082, 2020018240|1000to10000 1.082, 2020018240|above10000 1.082, 2020024230|below1000 0.630, 2020024230|1000to10000 0.630, 2020024230|above10000 0.630, 2020033490|below1000 1.000, 2020033490|1000to10000 1.000, 2020033490|above10000 1.000, 2020065840|below1000 1.000, 2020065840|1000to10000 1.000, 2020065840|above10000 1.000, 2020071190|below1000 1.000, 2020071190|1000to10000 1.000, 2020071190|above10000 1.000, 3020000010|below1000 1.000, 3020000010|1000to10000 1.000, 3020000010|above10000 1.000, 3020003790|below1000 1.000, 3020003790|1000to10000 1.000, 3020003790|above10000 1.000, 3020008670|below1000 1.000, 3020008670|1000to10000 1.000, 3020008670|above10000 1.000, 3020024310|below1000 1.000, 3020024310|1000to10000 1.000, 3020024310|above10000 1.000, 4020000010|below1000 1.000, 4020000010|1000to10000 1.000, 4020000010|above10000 1.000, 4020006940|below1000 1.000, 4020006940|1000to10000 1.000, 4020006940|above10000 1.000, 4020015090|below1000 1.530, 4020015090|1000to10000 1.530, 4020015090|above10000 1.790, 4020024190|below1000 0.534, 4020024190|1000to10000 1.873, 4020024190|above10000 3.000, 4020034510|below1000 0.820, 4020034510|1000to10000 1.536, 4020034510|above10000 1.122, 4020050220|below1000 1.000, 4020050220|1000to10000 1.000, 4020050220|above10000 1.000, 5020000010|below1000 1.000, 5020000010|1000to10000 1.000, 5020000010|above10000 1.000, 5020015660|below1000 1.000, 5020015660|1000to10000 1.000, 5020015660|above10000 1.000, 5020037270|below1000 1.000, 5020037270|1000to10000 1.000, 5020037270|above10000 1.000, 5020049720|below1000 2.094, 5020049720|1000to10000 0.698, 5020049720|above10000 1.118, 5020082270|below1000 0.824, 5020082270|1000to10000 0.964, 5020082270|above10000 0.824, 6020000010|below1000 1.004, 6020000010|1000to10000 3.013, 6020000010|above10000 0.458, 6020006540|below1000 0.824, 6020006540|1000to10000 1.319, 6020006540|above10000 0.824, 6020008320|below1000 0.855, 6020008320|1000to10000 1.170, 6020008320|above10000 1.170, 6020014330|below1000 1.214, 6020014330|1000to10000 1.214, 6020014330|above10000 1.038, 6020017370|below1000 1.000, 6020017370|1000to10000 1.000, 6020017370|above10000 1.000, 6020021870|below1000 1.717, 6020021870|1000to10000 1.717, 6020021870|above10000 1.717, 6020029280|below1000 1.042, 6020029280|1000to10000 0.761, 6020029280|above10000 0.891, 7020000010|below1000 1.655, 7020000010|1000to10000 1.033, 7020000010|above10000 1.936, 7020014250|below1000 1.487, 7020014250|1000to10000 0.678, 7020014250|above10000 1.271, 7020021430|below1000 1.047, 7020021430|1000to10000 0.559, 7020021430|above10000 0.765, 7020024600|below1000 1.165, 7020024600|1000to10000 0.622, 7020024600|above10000 0.851, 7020038340|below1000 1.214, 7020038340|1000to10000 1.038, 7020038340|above10000 1.214, 7020046750|below1000 1.265, 7020046750|1000to10000 0.675, 7020046750|above10000 0.790, 7020047840|below1000 1.265, 7020047840|1000to10000 0.925, 7020047840|above10000 1.265, 7020065090|below1000 1.000, 7020065090|1000to10000 1.000, 7020065090|above10000 1.000, 8020000010|below1000 1.000, 8020000010|1000to10000 1.000, 8020000010|above10000 1.000, 8020008900|below1000 1.000, 8020008900|1000to10000 1.000, 8020008900|above10000 1.000
    lake multiplies celerity (times, after the bounds): lake 0.029
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.577    0.430    0.736    1.390    0.736    0.430
    k of 5 km, h        2.41     3.23     1.89     1.00     1.89     3.23
```

## 2000-2003_search_6knots_0.05-2.5_finegrid_region-3sizes-split300-3000-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9260 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_finegrid_region-3sizes-split300-3000-lake': 0.8717841735046348, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_6knots_0.05-2.5_region-size-split1000-lake': 0.8647836725364957, '2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake': 0.8638354502405925}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.577
    10 to 100 km2: c = 0.577 -0.147 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.430 +0.306 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.654 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.390 -0.654 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.306 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.430
    region_size multiplies celerity (times, before the bounds): 1020000010|below300 1.000, 1020000010|300to3000 1.000, 1020000010|above3000 1.000, 1020011530|below300 0.408, 1020011530|300to3000 1.047, 1020011530|above3000 0.478, 1020018110|below300 1.000, 1020018110|300to3000 1.000, 1020018110|above3000 1.000, 1020021940|below300 0.462, 1020021940|300to3000 0.462, 1020021940|above3000 0.462, 1020027430|below300 1.000, 1020027430|300to3000 1.000, 1020027430|above3000 1.000, 1020034170|below300 1.000, 1020034170|300to3000 1.000, 1020034170|above3000 1.000, 1020035180|below300 1.000, 1020035180|300to3000 1.000, 1020035180|above3000 1.000, 1020040190|below300 1.000, 1020040190|300to3000 1.000, 1020040190|above3000 1.000, 2020000010|below300 0.704, 2020000010|300to3000 1.127, 2020000010|above3000 1.127, 2020003440|below300 0.514, 2020003440|300to3000 2.471, 2020003440|above3000 1.127, 2020018240|below300 1.082, 2020018240|300to3000 1.265, 2020018240|above3000 1.082, 2020024230|below300 0.630, 2020024230|300to3000 0.630, 2020024230|above3000 0.630, 2020033490|below300 1.000, 2020033490|300to3000 1.000, 2020033490|above3000 1.000, 2020065840|below300 1.000, 2020065840|300to3000 1.000, 2020065840|above3000 1.000, 2020071190|below300 1.000, 2020071190|300to3000 1.000, 2020071190|above3000 1.000, 3020000010|below300 1.000, 3020000010|300to3000 1.000, 3020000010|above3000 1.000, 3020003790|below300 1.000, 3020003790|300to3000 1.000, 3020003790|above3000 1.000, 3020008670|below300 1.000, 3020008670|300to3000 1.000, 3020008670|above3000 1.000, 3020024310|below300 1.000, 3020024310|300to3000 1.000, 3020024310|above3000 1.000, 4020000010|below300 1.000, 4020000010|300to3000 1.000, 4020000010|above3000 1.000, 4020006940|below300 1.000, 4020006940|300to3000 1.000, 4020006940|above3000 1.000, 4020015090|below300 1.530, 4020015090|300to3000 1.530, 4020015090|above3000 1.790, 4020024190|below300 1.000, 4020024190|300to3000 0.731, 4020024190|above3000 2.192, 4020034510|below300 1.122, 4020034510|300to3000 1.122, 4020034510|above3000 1.313, 4020050220|below300 1.000, 4020050220|300to3000 1.000, 4020050220|above3000 1.000, 5020000010|below300 1.000, 5020000010|300to3000 1.000, 5020000010|above3000 1.000, 5020015660|below300 1.000, 5020015660|300to3000 1.000, 5020015660|above3000 1.000, 5020037270|below300 1.000, 5020037270|300to3000 1.000, 5020037270|above3000 1.000, 5020049720|below300 6.281, 5020049720|300to3000 0.816, 5020049720|above3000 0.698, 5020082270|below300 0.824, 5020082270|300to3000 0.964, 5020082270|above3000 0.824, 6020000010|below300 1.004, 6020000010|300to3000 2.201, 6020000010|above3000 0.536, 6020006540|below300 0.824, 6020006540|300to3000 0.824, 6020006540|above3000 0.824, 6020008320|below300 0.731, 6020008320|300to3000 0.855, 6020008320|above3000 1.369, 6020014330|below300 0.887, 6020014330|300to3000 1.420, 6020014330|above3000 1.038, 6020017370|below300 1.000, 6020017370|300to3000 1.000, 6020017370|above3000 1.000, 6020021870|below300 1.468, 6020021870|300to3000 2.009, 6020021870|above3000 2.009, 6020029280|below300 0.891, 6020029280|300to3000 0.651, 6020029280|above3000 0.891, 7020000010|below300 1.414, 7020000010|300to3000 2.265, 7020000010|above3000 0.883, 7020014250|below300 1.487, 7020014250|300to3000 0.678, 7020014250|above3000 0.794, 7020021430|below300 0.765, 7020021430|300to3000 0.765, 7020021430|above3000 0.654, 7020024600|below300 0.996, 7020024600|300to3000 1.363, 7020024600|above3000 0.454, 7020038340|below300 1.214, 7020038340|300to3000 1.038, 7020038340|above3000 1.038, 7020046750|below300 1.265, 7020046750|300to3000 1.082, 7020046750|above3000 0.675, 7020047840|below300 1.082, 7020047840|300to3000 1.265, 7020047840|above3000 1.082, 7020065090|below300 1.000, 7020065090|300to3000 1.000, 7020065090|above3000 1.000, 8020000010|below300 1.000, 8020000010|300to3000 1.000, 8020000010|above3000 1.000, 8020008900|below300 1.000, 8020008900|300to3000 1.000, 8020008900|above3000 1.000
    lake multiplies celerity (times, after the bounds): lake 0.029
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.577    0.430    0.736    1.390    0.736    0.430
    k of 5 km, h        2.41     3.23     1.89     1.00     1.89     3.23
```

## 2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9302 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_finegrid_region-size-split1000-lake': 0.8638354502405925, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_6knots_0.05-2.5_region-size-split3000-lake': 0.8666194371371417, '2000-2003_search_6knots_0.05-2.5_region-size-split1000-lake': 0.8647836725364957}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.321
    10 to 100 km2: c = 0.321 +0.131 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.451 +0.285 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.797 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.533 -0.797 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.262 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.474
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.517, 1020011530|larger 1.132, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.500, 1020021940|larger 0.427, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.761, 2020000010|larger 1.219, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.170, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.655, 4020024190|smaller 0.534, 4020024190|larger 1.873, 4020034510|smaller 0.820, 4020034510|larger 1.536, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.936, 5020049720|larger 0.645, 5020082270|smaller 0.761, 5020082270|larger 0.891, 6020000010|smaller 1.740, 6020000010|larger 0.580, 6020006540|smaller 0.891, 6020006540|larger 0.761, 6020008320|smaller 0.855, 6020008320|larger 1.170, 6020014330|smaller 1.122, 6020014330|larger 0.959, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.857, 6020029280|smaller 1.042, 6020029280|larger 0.761, 7020000010|smaller 1.655, 7020000010|larger 0.883, 7020014250|smaller 1.740, 7020014250|larger 0.678, 7020021430|smaller 0.968, 7020021430|larger 0.604, 7020024600|smaller 1.260, 7020024600|larger 0.575, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.170, 7020046750|larger 0.731, 7020047840|smaller 1.170, 7020047840|larger 1.000, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.321    0.451    0.736    1.533    0.736    0.474
    k of 5 km, h        4.33     3.08     1.89     0.91     1.89     2.93
```

## 2000-2003_search_6knots_0.05-2.5_region-size-8gauges-x4-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9399 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_region-size-8gauges-x4-lake': 0.8746248166098766, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2000-2003_search_6knots_0.05-2.5_region-size-lake': 0.8742594424414916}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.098 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.451 +0.285 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.797 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.533 -0.797 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.285 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.451
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.707, 1020011530|larger 0.442, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.297, 1020021940|larger 0.500, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.891, 2020000010|larger 5.858, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.170, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.936, 4020024190|smaller 0.855, 4020024190|larger 3.000, 4020034510|smaller 1.122, 4020034510|larger 1.122, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.655, 5020049720|larger 0.595, 5020082270|smaller 0.891, 5020082270|larger 0.891, 6020000010|smaller 1.740, 6020000010|larger 0.496, 6020006540|smaller 1.042, 6020006540|larger 0.761, 6020008320|smaller 1.000, 6020008320|larger 1.170, 6020014330|smaller 1.122, 6020014330|larger 0.959, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.587, 6020029280|smaller 0.891, 6020029280|larger 0.891, 7020000010|smaller 1.209, 7020000010|larger 0.883, 7020014250|smaller 0.929, 7020014250|larger 1.271, 7020021430|smaller 0.827, 7020021430|larger 0.595, 7020024600|smaller 1.260, 7020024600|larger 1.260, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.000, 7020046750|larger 0.731, 7020047840|smaller 1.170, 7020047840|larger 1.000, 7020065090|smaller 1.682, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.451    0.736    1.533    0.736    0.451
    k of 5 km, h        3.93     3.08     1.89     0.91     1.89     3.08
```

## 2000-2003_search_6knots_0.05-2.5_region-size-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9410 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_region-size-lake': 0.8742594424414916, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5': 0.8921600672565947, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2000-2003_search_10knots_0.05-2.5_region-size-lake': 0.8743605521378857}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.098 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.451 +0.285 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.797 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.533 -0.797 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.285 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.451
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.707, 1020011530|larger 0.442, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.500, 1020021940|larger 0.500, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.891, 2020000010|larger 5.858, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.170, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.936, 4020024190|smaller 0.855, 4020024190|larger 3.000, 4020034510|smaller 1.122, 4020034510|larger 1.122, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.655, 5020049720|larger 1.414, 5020082270|smaller 0.891, 5020082270|larger 0.891, 6020000010|smaller 1.740, 6020000010|larger 0.496, 6020006540|smaller 1.042, 6020006540|larger 0.761, 6020008320|smaller 1.000, 6020008320|larger 1.170, 6020014330|smaller 1.122, 6020014330|larger 0.959, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.587, 6020029280|smaller 0.891, 6020029280|larger 0.891, 7020000010|smaller 1.209, 7020000010|larger 0.883, 7020014250|smaller 0.929, 7020014250|larger 1.271, 7020021430|smaller 0.827, 7020021430|larger 0.707, 7020024600|smaller 1.260, 7020024600|larger 1.260, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.000, 7020046750|larger 0.731, 7020047840|smaller 1.170, 7020047840|larger 1.000, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.451    0.736    1.533    0.736    0.451
    k of 5 km, h        3.93     3.08     1.89     0.91     1.89     3.08
```

## 2000-2003_search_6knots_0.05-2.5_region-size-split1000-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9313 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_region-size-split1000-lake': 0.8647836725364957, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_6knots_0.05-2.5_region-size-lake': 0.8742594424414916, '2000-2003_search_6knots_0.05-2.5_region-size-split3000-lake': 0.8666194371371417}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.098 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.451 +0.285 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.797 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.533 -0.797 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.285 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.451
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.517, 1020011530|larger 1.132, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.500, 1020021940|larger 0.427, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.761, 2020000010|larger 1.219, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.170, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.655, 4020024190|smaller 0.534, 4020024190|larger 1.873, 4020034510|smaller 0.820, 4020034510|larger 1.536, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.936, 5020049720|larger 0.645, 5020082270|smaller 0.761, 5020082270|larger 0.891, 6020000010|smaller 1.740, 6020000010|larger 0.580, 6020006540|smaller 0.891, 6020006540|larger 0.761, 6020008320|smaller 0.855, 6020008320|larger 1.170, 6020014330|smaller 1.122, 6020014330|larger 0.959, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 1.857, 6020029280|smaller 1.042, 6020029280|larger 0.761, 7020000010|smaller 1.655, 7020000010|larger 0.883, 7020014250|smaller 1.740, 7020014250|larger 0.678, 7020021430|smaller 0.968, 7020021430|larger 0.604, 7020024600|smaller 1.260, 7020024600|larger 0.575, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.170, 7020046750|larger 0.731, 7020047840|smaller 1.170, 7020047840|larger 1.000, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.451    0.736    1.533    0.736    0.451
    k of 5 km, h        3.93     3.08     1.89     0.91     1.89     3.08
```

## 2000-2003_search_6knots_0.05-2.5_region-size-split3000-lake

Fitted by coordinate descent, 6211 gauges, loss 0.9320 against the baseline 1.1711.

```
  (one joint fit)
```

Mean |lag| on the validation years: {'baseline': 1.1426864313385923, '2000-2003_search_6knots_0.05-2.5_region-size-split3000-lake': 0.8666194371371417, '2004-2007_grid15_2coef_gauges-100km2': 0.9048202358271824, '2000-2003_search_10knots_0.05-2.5_region-climate-lake': 0.8747534190433724, '2000-2003_search_6knots_0.05-2.5_region-size-lake': 0.8742594424414916, '2000-2003_search_6knots_0.05-2.5_region-size-8gauges-x4-lake': 0.8746248166098766}

```
  celerity in m/s, held within 0.05 to 2.5; k = length / celerity; x = 0.2
    area < 10 km2: c = 0.354
    10 to 100 km2: c = 0.354 +0.098 * log10(area / 10 km2)
    100 to 1,000 km2: c = 0.451 +0.285 * log10(area / 100 km2)
    1,000 to 10,000 km2: c = 0.736 +0.797 * log10(area / 1,000 km2)
    10,000 to 100,000 km2: c = 1.533 -0.797 * log10(area / 10,000 km2)
    100,000 to 1,000,000 km2: c = 0.736 -0.285 * log10(area / 100,000 km2)
    area > 1,000,000 km2: c = 0.451
    region_size multiplies celerity (times, before the bounds): 1020000010|smaller 1.000, 1020000010|larger 1.000, 1020011530|smaller 0.604, 1020011530|larger 0.517, 1020018110|smaller 1.000, 1020018110|larger 1.000, 1020021940|smaller 0.500, 1020021940|larger 0.427, 1020027430|smaller 1.000, 1020027430|larger 1.000, 1020034170|smaller 1.000, 1020034170|larger 1.000, 1020035180|smaller 1.000, 1020035180|larger 1.000, 1020040190|smaller 1.000, 1020040190|larger 1.000, 2020000010|smaller 0.891, 2020000010|larger 5.858, 2020003440|smaller 0.761, 2020003440|larger 1.219, 2020018240|smaller 1.170, 2020018240|larger 1.000, 2020024230|smaller 0.630, 2020024230|larger 0.630, 2020033490|smaller 1.000, 2020033490|larger 1.000, 2020065840|smaller 1.000, 2020065840|larger 1.000, 2020071190|smaller 1.000, 2020071190|larger 1.000, 3020000010|smaller 1.000, 3020000010|larger 1.000, 3020003790|smaller 1.000, 3020003790|larger 1.000, 3020008670|smaller 1.000, 3020008670|larger 1.000, 3020024310|smaller 1.000, 3020024310|larger 1.000, 4020000010|smaller 1.000, 4020000010|larger 1.000, 4020006940|smaller 1.000, 4020006940|larger 1.000, 4020015090|smaller 1.414, 4020015090|larger 1.655, 4020024190|smaller 0.731, 4020024190|larger 3.000, 4020034510|smaller 1.122, 4020034510|larger 1.122, 4020050220|smaller 1.000, 4020050220|larger 1.000, 5020000010|smaller 1.000, 5020000010|larger 1.000, 5020015660|smaller 1.000, 5020015660|larger 1.000, 5020037270|smaller 1.000, 5020037270|larger 1.000, 5020049720|smaller 1.655, 5020049720|larger 0.552, 5020082270|smaller 0.891, 5020082270|larger 0.891, 6020000010|smaller 1.740, 6020000010|larger 0.496, 6020006540|smaller 0.891, 6020006540|larger 0.761, 6020008320|smaller 0.855, 6020008320|larger 1.170, 6020014330|smaller 1.313, 6020014330|larger 0.959, 6020017370|smaller 1.000, 6020017370|larger 1.000, 6020021870|smaller 1.587, 6020021870|larger 2.542, 6020029280|smaller 0.891, 6020029280|larger 0.891, 7020000010|smaller 1.655, 7020000010|larger 2.265, 7020014250|smaller 0.929, 7020014250|larger 0.678, 7020021430|smaller 0.827, 7020021430|larger 0.604, 7020024600|smaller 1.260, 7020024600|larger 0.420, 7020038340|smaller 1.122, 7020038340|larger 0.959, 7020046750|smaller 1.170, 7020046750|larger 0.624, 7020047840|smaller 1.369, 7020047840|larger 0.855, 7020065090|smaller 1.000, 7020065090|larger 1.000, 8020000010|smaller 1.000, 8020000010|larger 1.000, 8020008900|smaller 1.000, 8020008900|larger 1.000
    lake multiplies celerity (times, after the bounds): lake 0.045
    before the multipliers of the factors:
    area km2              10      100     1000    10000   100000    1e+06
    celerity           0.354    0.451    0.736    1.533    0.736    0.451
    k of 5 km, h        3.93     3.08     1.89     0.91     1.89     3.08
```

## 2000-2003_squared_gauges-1000km2

Scored 2000-01-01 to 2004-01-01, 2790 gauges, loss 1.2799 against the baseline 1.7006.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = -0.5246 +3.7321 * a -0.8951 * a**2
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.152    0.330    1.033    1.164    1.082    0.452
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## 2000-2003_squared_gauges-100km2_RECOMMENDED

Scored 2000-01-01 to 2004-01-01, 6211 gauges, loss 0.9866 against the baseline 1.1711.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = +0.4400 +0.2770 * a +0.4180 * a**2
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.584    0.545    0.746    1.089    1.233    1.249
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## 2004-2007_grid15_2coef_gauges-100km2

Scored 2004-01-01 to 2008-01-01, 5892 gauges, loss 0.9048 against the baseline 1.1427.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = +0.5000 +0.7857 * a
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.373    0.561    0.790    0.986    1.114    1.184
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## 2004-2007_squared_gauges-100km2_from-2000-2003-best

Scored 2004-01-01 to 2008-01-01, 5892 gauges, loss 0.9030 against the baseline 1.1427.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = +0.4511 +0.2312 * a +0.5190 * a**2
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.630    0.548    0.766    1.129    1.242    1.250
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## 2004-2007_squared_gauges-100km2_from-baseline

Scored 2004-01-01 to 2008-01-01, 5892 gauges, loss 0.9046 against the baseline 1.1427.

```
  a = log10(area / 100 km2)    l = log10(length / 5 km)
  celerity = 0.15 * (1.25 / 0.15) ** sigmoid(z) m/s    k = length / celerity
  z = +0.1879 +1.1433 * a +0.6215 * a**2
  x = 0.2 for every river
  celerity (m/s) and x of a 5 km reach by drainage area:
    area km2         10      100     1000    10000   100000    1e+06
    celerity      0.363    0.478    0.960    1.232    1.250    1.250
    x             0.200    0.200    0.200    0.200    0.200    0.200
```

## Validation: 2000-2003_gauges-100km2_fits-of-both-periods

```
{
  "baseline": 1.1710535090468206,
  "2000-2003_squared_gauges-100km2_RECOMMENDED": 0.9866271846610585,
  "2004-2007_squared_gauges-100km2_from-2000-2003-best": 0.9869641771468916,
  "2004-2007_squared_gauges-100km2_from-baseline": 0.9933503214264586,
  "2004-2007_grid15_2coef_gauges-100km2": 0.9894993248063632
}
```

## Validation: 2004-2007_gauges-1000km2

```
{
  "baseline": 1.7622204844508116,
  "run-20261015-203308": 1.2805304602781706,
  "run-20261015-204349": 1.2752009489181517
}
```

## Validation: 2004-2007_gauges-100km2

```
{
  "baseline": 1.1426864328664574,
  "run-20261015-203308": 0.9385771186788469,
  "run-20261015-204349": 0.9186789992581496,
  "run-20261015-205807": 0.9059972501239183
}
```

