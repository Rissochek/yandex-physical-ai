# Практика 2. Обучение PPO в MuJoCo Playground (PandaPickCube)

## Автор и окружение
- **Автор:** Юнусов Руслан Асифович, МАИ, группа М8О-409Б-23
- **GPU:** NVIDIA RTX 4060 Laptop GPU (8 GB)
- **Контейнер:** Docker-образ `mujoco-vnc`, контейнер `mujoco-sim` (VNC: `http://localhost:6080/vnc.html`)
- **Стек:** MuJoCo 3.5.0, JAX (CUDA 12), PyTorch 2.14.1+cu130, MuJoCo Playground (среда `PandaPickCube`), RSL-RL 6.1.0 (PPO)
- **Настройки:** `XLA_PYTHON_CLIENT_PREALLOCATE=false` (JAX и PyTorch делят 8 GB видеопамяти); в `wrapper_torch.py` добавлена защита `torch.nan_to_num` от редких NaN в MJX-симуляции. При запуске `inference.py` JAX выводил предупреждение `RuntimeWarning: overflow encountered in cast`, на ход и результаты оценки оно не повлияло (`eval_exit_code = 0` у всех прогонов).

## Урок 2. Параметры по умолчанию

| Параметр | Где задаётся | Как изменить | Значение по умолчанию |
|---|---|---|---|
| `num_envs` | `train.py` (CLI-флаг) / `device_utils.py` (`default_num_envs`) | `--num_envs` | `4096` на CUDA (`64` на CPU/MPS) |
| `learning_rate` | `config.py` / `manipulation_params.rsl_rl_config("PandaPickCube")` | `algorithm["learning_rate"]` | `0.001` |
| `max_iters` | `train.py` (CLI-флаг) | `--max_iters` | `1001` |
| `gripper_box` | `mujoco_playground`, `registry.get_default_config("PandaPickCube")` | `env_cfg.reward_config.scales.gripper_box` | `4.0` |

Остальные базовые значения: `box_target = 8.0`, `no_floor_collision = 0.25`, `robot_target_qpos = 0.3` (в `env_cfg.reward_config.scales`), `--save_interval = 50`, `--seed = 1`.

## Урок 6. Сводная таблица экспериментов

`Δ` считаются относительно `baseline`. В прогонах с изменённой функцией награды (`box_target_strong`, `qpos_strong`) `final mean_reward` измерен со **смещёнными** весами, поэтому `Δ mean_reward` формально показывает сдвиг в шкале обучения, а честное сравнение качества выполняется в **базовой среде** через `inference.py` (стандартные веса `env_cfg`): `Success Rate` на 10 эпизодах (успех, если `||target_pos − box_pos|| < 0.05 м`), `eval_mean_reward` и число захватов (`max_cube_z > 0.2 м`).

| Эксперимент | Что изменено | final mean_reward | Δ mean_reward | Время обучения | Success Rate (10 эп.) | Δ SR | eval_mean_reward | Захваты |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | — (по умолчанию) | 1353.91 | — | 47 мин 39 с (2859 с) | 9/10 | — | 1507.69 | 10/10 |
| `num_envs_2048` | `--num_envs 2048` | 1271.15 | −82.76 | 28 мин 02 с (1682 с) | 9/10 | 0 | 1354.34 | 10/10 |
| `box_target_strong` | `box_target = 40.0` (вместо `8.0`) | 930.13 | −423.78 | 47 мин 50 с (2870 с) | 0/10 | −9 (−90 п.п.) | 506.84 | 0/10 |
| `qpos_strong` | `robot_target_qpos = 30.0` (вместо `0.3`) | 4538.10 | +3184.19 | 39 мин 44 с (2384 с) | 0/10 | −9 (−90 п.п.) | 106.82 | 0/10 |

**Вывод.** Уменьшение `num_envs` с `4096` до `2048` сократило время обучения на 41% (47.7 → 28.0 мин) при том же числе итераций, сохранив `Success Rate = 9/10`, тогда как `mean_reward` снизился на `82.76`, а `eval_mean_reward` — до `1354.34` (в том числе из-за эпизода 7 с `reward = 550.16`, хотя куб дошёл до цели за `0.014 м`), поскольку за итерацию собирается вдвое меньше опыта (`82.0M` против `164.0M` шагов). Усиление `box_target` до `40.0` разрушило баланс наград и стабильность обучения: разреженный сигнал доставки доминирует до освоения захвата, поэтому `Mean policy std` вырос с `6.35` до `19.92`, доля шагов без касания стола (`no_floor_collision`) упала с `0.988` до `0.690`, компонента `box_target` просела с `0.714` до `0.071`, и агент не сделал ни одного захвата (`SR = 0/10`). Эксперимент `robot_target_qpos = 30.0` — классический reward hacking: `final mean_reward` взлетел до `4538.10` (`+3184.19`), политика сжалась (`Mean policy std = 0.53`) и просто удерживала целевую позу суставов (`robot_target_qpos = 0.996`, `no_floor_collision = 1.000`), игнорируя куб (`box_target = 0.000`, `gripper_box = 0.042`). При проверке в базовой среде `eval_mean_reward` обвалился до `106.82`, а `SR = 0/10`. Главный урок: `mean_reward` нельзя напрямую сравнивать при разных весах награды, а реальное решение задачи нужно оценивать независимой метрикой (`Success Rate`).

## Урок 7. Собственный эксперимент: `gripper_box_strong`

- **Изменён ровно один параметр:** `env_cfg.reward_config.scales.gripper_box = 12.0` (вместо `4.0`). Всё остальное — как в `baseline` (`num_envs = 4096`, `max_iters = 1001`, `seed = 1`).
- **Гипотеза:**
  - *`mean_reward`:* вырастет относительно `baseline`, так как увеличен вес плотной награды за близость схвата к кубу, которую агент получает почти на каждом шаге.
  - *`Success Rate`:* останется примерно на уровне `baseline` (`≈9/10`) или немного вырастет — более сильный стимул приблизиться к кубу должен помочь быстрее перейти к захвату.
- **Результаты:** `final mean_reward = 1770.79` (`Δ = +416.88` к `baseline`, в изменённой шкале награды), `Success Rate = 0/10` (`Δ = −9`, `−90 п.п.`), захватов `0/10`, `eval_mean_reward = 694.16` (в базовой среде, против `1507.69` у `baseline`), время обучения `47 мин 15 с` (`2835 с`). Конечное расстояние куба до цели в эпизодах: `0.228–0.436 м` при пороге `0.05 м`.
- **Проверка гипотезы:**
  - по `mean_reward` — **подтвердилась** (`+416.88`);
  - по `Success Rate` — **не подтвердилась** (`9/10 → 0/10`).
- **Механизм.** В конце обучения компонента `gripper_box` выросла до `0.958` (`baseline: 0.891`), тогда как `box_target` обвалилась до `0.077` (`baseline: 0.714`), а `robot_target_qpos` снизилась до `0.194` (`baseline: 0.407`). Утроенный вес `gripper_box` сделал удержание схвата рядом с кубом самым выгодным поведением: эта награда плотная и почти безрисковая, а смыкание пальцев и подъём куба могут временно ухудшить близость или уронить куб. На фоне усиленного `gripper_box` относительный вклад `box_target` в суммарный сигнал ослаб, и PPO сошёлся к локальному оптимуму без захвата и переноса. `Mean policy std` снизился с `6.35` до `3.72` (это всё ещё заметный разброс, не вырождение в детерминированную политику, как в `qpos_strong` с `std = 0.53`), но этого не хватило, чтобы выбраться из выгодной shaping-ловушки: при оценке в базовой среде (`inference.py`) `eval_mean_reward` упал до `694.16`, а `SR = 0/10`.

## Диагностика финальной итерации (1000/1001) и разброс ошибок

| Эксперимент | `box_target` | `gripper_box` | `robot_target_qpos` | `no_floor_collision` | `Mean policy std` | Ошибка до цели (10 эп.) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.714 | 0.891 | 0.407 | 0.988 | 6.35 | 0.001–0.058 м |
| `num_envs_2048` | 0.606 | 0.871 | 0.192 | 0.984 | 4.82 | 0.006–0.065 м |
| `box_target_strong` | 0.071 | 0.747 | 0.309 | 0.690 | 19.92 | 0.227–0.436 м |
| `qpos_strong` | 0.000 | 0.042 | 0.996 | 1.000 | 0.53 | 0.228–0.436 м |
| `gripper_box_strong` | 0.077 | 0.958 | 0.194 | 0.985 | 3.72 | 0.228–0.436 м |

## Воспроизводимость

Все команды выполняются внутри контейнера `mujoco-sim` из `/workspace` (смонтирован из `C:\Users\rusla\ap-physicalai-1`) с переменной окружения `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

Для прогонов с изменённым весом награды нужно временно добавить одну строку в `train.py` между строками 85 и 86 (сразу после `apply_mjx_overrides_to_playground_cfg(env_cfg)` и перед `raw_env = registry.load(ENV_NAME, config=env_cfg)`):

```python
env_cfg = registry.get_default_config(ENV_NAME)
apply_mjx_overrides_to_playground_cfg(env_cfg)
# Пример для box_target_strong (после запуска вернуть исходное состояние):
env_cfg.reward_config.scales.box_target = 40.0
raw_env = registry.load(ENV_NAME, config=env_cfg)
```

Команды запуска всех 5 экспериментов:

```bash
# 1. baseline (без изменений в train.py)
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u train.py --exp_name baseline

# 2. num_envs_2048 (без изменений в train.py)
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u train.py --num_envs 2048 --exp_name num_envs_2048

# 3. box_target_strong: env_cfg.reward_config.scales.box_target = 40.0 в train.py (строка 86)
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u train.py --exp_name box_target_strong

# 4. qpos_strong: env_cfg.reward_config.scales.robot_target_qpos = 30.0 в train.py (строка 86)
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u train.py --exp_name qpos_strong

# 5. gripper_box_strong: env_cfg.reward_config.scales.gripper_box = 12.0 в train.py (строка 86)
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u train.py --exp_name gripper_box_strong
```

Оценка (для каждого `<EXP>` из списка выше; `inference.py` всегда загружает базовый `env_cfg`, строки 100–102 и 312–314):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python3 -u inference.py --checkpoint logs/<EXP>/model_1000.pt --episodes 10
```

Пороги оценки (`inference.py`, строки 60–64): захват засчитывается при `max_cube_z > 0.2 м`, успех эпизода — при `||target_pos − box_pos|| < 0.05 м`. Сырые метрики и логи всех 5 прогонов сохранены в `logs/practice2_suite/metrics.json`.
