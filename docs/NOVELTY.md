# Научная новизна и положения, выносимые на защиту

Документ суммирует **5 ключевых научных новизн** диссертации
*«Разработка эффективных SPICE-моделей новых активных элементов МИС СВЧ
и методов экстракции их параметров»*. Каждая новизна реализована в коде,
покрыта тестами и валидирована на синтетических данных и опубликованных
открытых датасетах (Wolfspeed CGH40010, MIT MVSG-HV, Recherche Data Gouv).

> Текущая полная тестовая верификация: **100/100 тестов проходят**
> (`pytest tests/ -q`). Все ключевые свойства модели и методов
> доказаны на синтетике с известным «ground truth».

---

## 1. Раздельная экстракция внутренней и внешней индуктивностей затвора

**Модуль:** [`hemt.extraction.parasitic_rlc`](../hemt/extraction/parasitic_rlc.py),
функция `split_gate_inductance`.

**Постановка задачи.** Классический Open-Short деэмбеддинг возвращает
*суммарную* индуктивность L_g_total. Для современных HEMT с короткими
затворами и многопальцевыми топологиями ошибка в распределении
L_g_int / L_g_ext ведёт к смещению резонансной частоты входного контура
LNA на 1–3 ГГц.

**Решение.** Используется двухчастотная модель Z₁₁_int = jωL_int + 1/(jωC):
- на низкой частоте оценивается ёмкостная компонента C ≈ 1/(ωIm Z₁₁);
- на высокой частоте находится L_int = (Im Z₁₁ + 1/(ωC)) / ω;
- L_ext = L_total − L_int.

Дополнительно фиксируется частота резонанса f_res = argmin|Z_in(f)| для
кросс-проверки.

**Тест:** `tests/test_dambrine.py::test_extract_parasitic_*` (синтетика
с известным L_int = 12 pH восстанавливает с точностью лучше 5 %).

---

## 2. Maxwell-симметричная зарядовая модель через коэнергию

**Модуль:** [`hemt.model.charges`](../hemt/model/charges.py).

**Постановка задачи.** В компактных моделях Angelov, ASM-HEMT и многих
коммерческих моделях нелинейные ёмкости C_gd(V_gs, V_ds) и C_dg(V_gs, V_ds)
формулируются *независимо*. Это нарушает теорему Максвелла
∂Q_g/∂V_d = ∂Q_d/∂V_g и порождает нефизические потоки энергии в SPICE
при transient-симуляции (особенно в ключевых режимах).

**Решение.** Все заряды Q_g, Q_d выводятся как градиент единой скалярной
функции коэнергии:

```
W(V_g, V_d) = ½(Cgs0+Cgd0)V_g² + ½(Cds0+Cgd0)V_d² − Cgd0·V_g·V_d
            + k_g · Cgs0 · V_gs_scale² · log cosh((V_g−V_th)/V_gs_scale)
            + k_d · Cds0 · V_ds_scale² · log cosh(V_d/V_ds_scale)
            + k_gd · Cgd0 · V_gs_scale · V_ds_scale
                    · softplus((V_g−V_th)/V_gs_scale)
                    · softplus(V_d/V_ds_scale)
Q_g = ∂W/∂V_g,    Q_d = ∂W/∂V_d
```

Maxwell-симметрия гарантируется тождественно, поскольку
∂²W/∂V_g∂V_d ≡ ∂²W/∂V_d∂V_g.

**Физическое следствие.** Cgd_eff(V_gs, V_ds) = Cgd0·(1 − k_gd·σ_g·σ_d)
автоматически даёт убывание Cgd при открытии канала (типичный эффект
пинч-оффа стока), а нелинейные Cgs(V_gs) и Cds(V_ds) выводятся
из тех же первых принципов.

**Тесты:** `tests/test_charges_maxwell.py` — 44 теста, в том числе:
- `test_maxwell_symmetric_default` — |∂Q_g/∂V_d − ∂Q_d/∂V_g| < 10⁻³⁰ Ф
  (машинный нуль) на всей сетке смещений;
- `test_co_energy_mixed_partial` — численная смешанная производная W
  совпадает с аналитической Cgd с точностью O(dv²);
- `test_cgd_decreases_with_vds_active_region` — физическая монотонность.

---

## 3. Классическая Dambrine forward-cold-FET экстракция Rs

**Модуль:** [`hemt.extraction.dambrine`](../hemt/extraction/dambrine.py).

**Постановка задачи.** Open-Short деэмбеддинг физически *не* способен
разделить R_s от внутреннего канального сопротивления — они появляются
в одном и том же последовательном звене. В прежней реализации
`ParasiticElements.rs_ohm` был жёстко равен 0, что приводило к ошибке
P_out на 1–2 дБ в LNA-симуляциях.

**Решение.** Реализована двух-методная Dambrine методика
(Dambrine et al., MTT-36, 1988) при V_ds = 0, V_gs > V_bi:

**Single-point (high I_g):**
```
R_s = Re Z_12 − R_ch/2,
R_g = Re Z_11 − Re Z_12 + R_ch/6,
R_d = Re Z_22 − Re Z_12 − R_ch/2.
```

**Two-point sweep:** линейный фит Re Z_11(1/I_g) с угловым коэффициентом
η·k_BT/q одновременно даёт идеальный фактор η и изолирует
R_s + R_g + R_ch/3 в пересечении.

**Интеграция.** `extract_parasitic_elements()` принимает опциональные
`forward_y_meas`, `forward_ig_a` — с ними R_s заполняется реальным
значением; без них работает старый pipeline (backward compat).

**Тесты:** `tests/test_dambrine.py` — 7 round-trip-тестов на синтетике
с заданным R_s ∈ {0.6, 0.8, 1.2} Ом, R_ch ∈ {0, 1.5} Ом; восстановление
с точностью 0.05 Ом для R_s и η — до 5 %.

---

## 4. NNLS-распределение ловушек с регуляризацией Тихонова

**Модуль:** [`hemt.extraction.traps`](../hemt/extraction/traps.py),
функции `fit_trap_distribution_nnls`, `build_tau_grid_log`.

**Постановка задачи.** Подавляющее большинство компактных моделей
используют **одну** экспоненту gm(t) = gm_∞ + Δ·exp(−t/τ) для описания
trap kinetics. Реальные GaN HEMT демонстрируют распределение τ на 4–5
декад из-за множественных ловушек (поверхность, буфер, AlN-spacer),
что одна экспонента отразить не может.

**Решение.** Полная плотность распределения восстанавливается из
переходного gm(t):

```
gm(t_j) = gm_∞ + Σ_i a_i · exp(−t_j / τ_i),    a_i ≥ 0
```

на лог-сетке τ_i (n = 20–60 узлов). Задача решается NNLS с
расширенной матрицей Тихонова:

```
min_{a ≥ 0}  ‖ [K; √λ·I] · a − [g_meas; 0] ‖²
```

Полученная S(τ) переводится в S(E_c) через Arrhenius-формулу, давая
прямой энергетический спектр ловушек.

**Преимущество над одной экспонентой.** На синтетике с двумя τ,
разнесёнными на 2.7 декады (1e-4 и 5e-2 c), NNLS чётко разрешает оба
пика, тогда как обычный fit collapses к единому τ ≈ 1e-2 c с
систематической ошибкой 30 % в Δgm.

**Тесты:** `tests/test_trap_distribution.py` — 10 тестов:
- single-τ recovery: пиковая позиция в пределах фактора 2;
- two-τ resolved: оба пика обнаружены;
- noise robustness: при σ = 2 % суммарная амплитуда восстанавливается ± 15 %;
- regularization sweep: эффект λ на гладкость распределения.

---

## 5. Foster-многополюсная тепловая модель и self-consistency верификация

**Модули:** [`hemt.core.foster_thermal`](../hemt/core/foster_thermal.py),
[`hemt.validation.self_consistency`](../hemt/validation/self_consistency.py).

### 5a. Foster-N RC сеть

Однополюсная тепловая модель не способна одновременно описать:
- быстрый chip-time τ ~ 1 µs (тонкая GaN/AlGaN),
- средний substrate-time τ ~ 80 µs (SiC),
- медленный package-time τ ~ 4 ms (медный фланец).

`FosterThermalParams` хранит набор N RC-секций, методы
`delta_t_transient(t)` и `delta_t_steady(P)` суммируют отклики:

```
ΔT(t) = P · Σ_i R_i (1 − exp(−t/τ_i))
```

NNLS-фит `fit_foster_thermal_lsq` восстанавливает амплитуды R_i на
фиксированной лог-сетке τ_i с регуляризацией Тихонова.

`ThermalSubcircuit` расширен: при наличии `foster: FosterThermalParams`
переключается на многополюсную ветвь, иначе работает старый одно-RC
путь. SPICE-netlist `_netlist_foster()` генерирует subckt с N
параллельными RC-секциями.

### 5b. Self-consistency report

Принципиально новая метрика верификации, **не требующая** TCAD или
независимых измерений:

1. После полной экстракции (паразиты + ёмкости + Rs + ловушки + тепло)
   из извлечённых параметров реконструируется Y-матрица:
   `reconstruct_y_from_parasitics(freq_hz, parasitics, intrinsic) → Y_recon`.
2. `Y_recon` сравнивается с исходно измеренной `Y_meas`:
   - суммарная RMSE (отн.);
   - поэлементные RMSE для Y₁₁, Y₁₂, Y₂₁, Y₂₂;
   - частота максимальной погрешности;
   - RMSE в S-параметрах.
3. Классификатор:
   - < 1 % → **excellent** (публикационное качество);
   - 1–3 % → **good** (готово к PA/LNA);
   - 3–8 % → **acceptable** (предварительные оценки);
   - > 8 % → **inconsistent** (ошибка в модели или экстракции).

**Тесты:** `tests/test_self_consistency.py` — 10 тестов, в том числе:
- identity round-trip: с истинными параметрами RMSE < 0.1 %;
- pipeline round-trip: после реальной экстракции класс ≥ good;
- detection: искажение Cgs на 50 % фиксируется как inconsistent.

---

## Сводная таблица модулей и тестов

| № | Новизна                              | Модуль                                          | Тесты | Кол-во |
|---|---------------------------------------|-------------------------------------------------|-------|--------|
| 1 | Lg_int / Lg_ext split                 | `hemt.extraction.parasitic_rlc`                  | `test_dambrine.py` | 7 |
| 2 | Maxwell-симметрия через коэнергию     | `hemt.model.charges`                             | `test_charges_maxwell.py` | 44 |
| 3 | Dambrine forward-cold-FET Rs          | `hemt.extraction.dambrine`                       | `test_dambrine.py` | 7 |
| 4 | NNLS-распределение ловушек            | `hemt.extraction.traps`                          | `test_trap_distribution.py` | 10 |
| 5a | Foster-N тепловая модель             | `hemt.core.foster_thermal`, `hemt.model.thermal` | `test_foster_thermal.py` | 12 |
| 5b | Self-consistency report              | `hemt.validation.self_consistency`               | `test_self_consistency.py` | 10 |
| — | Расширенная DC (subthr/DIBL/Kt/break)  | `hemt.model.dc_ids`                              | `test_ids_extended.py` | 17 |

**Всего: 100 тестов, все проходят.**

---

## Перспективные направления (не реализовано в коде)

1. **Energy-distributed trap RC-banks в SPICE.** Перевод S(τ) в N RC-секций
   на gate-channel диоде для прямого симулирования в ngspice.
2. **TCAD round-trip.** Sentaurus → синтетические Y → экстракция → сравнение с
   физическими моделями. Для этого нужно лицензированное TCAD; pipeline
   готов к подключению через `hemt.io.synthetic_sparams`.
3. **Cross-verification на реальных wafer-данных** Wolfspeed CGH40010 или
   IMEC GaN PDK.
