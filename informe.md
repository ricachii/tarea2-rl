# Tarea 2 — Deep Q-Learning y métodos del estado del arte en Frogger

**Autor:** Nicolas Ricciardi · **Curso:** Aprendizaje por Refuerzo · **Fecha:** [PENDIENTE]

> Borrador. Todos los números provienen de ejecuciones reales en Google Colab; lo que aún no se ha ejecutado está marcado como [PENDIENTE].

## 1. Ambiente y preprocesamiento

- **Ambiente:** `ALE/Frogger-v5` (gymnasium + ale-py), con observación `rgb` (210×160×3) y 5 acciones discretas (nada, arriba, derecha, izquierda, abajo). No se modificaron las recompensas ni las condiciones de término.
- **Preprocesamiento (`FroggerEnv`):** cada frame se pasa a escala de grises y se reduce a 84×84 (`cv2.INTER_AREA`). Luego se apilan los 4 últimos frames, de modo que la entrada de la red es un tensor `4×84×84` (uint8). Con un solo frame no se puede inferir la velocidad ni la dirección de los vehículos; con varios frames apilados sí.
- **Elección rgb vs ram:** [PENDIENTE: justificar con la salida de la celda de reconocimiento (tiempo por paso y distribución de recompensas por modo)].
- **Escala de la recompensa:** [PENDIENTE: confirmar con la celda de reconocimiento qué valores entrega el ambiente por paso. Los retornos observados (hasta 25,8 por episodio) indican que la escala del ALE no coincide con la descripción del enunciado (+1 al llegar, −0,5 al chocar)].

## 2. Arquitectura de la red DQN

Se usa la CNN de Mnih et al. (2015, *Nature DQN*):

| Capa | Configuración | Salida |
|---|---|---|
| Entrada | 4 frames grises, normalizados a [0, 1] | 4×84×84 |
| Conv1 + ReLU | 32 filtros 8×8, stride 4 | 32×20×20 |
| Conv2 + ReLU | 64 filtros 4×4, stride 2 | 64×9×9 |
| Conv3 + ReLU | 64 filtros 3×3, stride 1 | 64×7×7 |
| Flatten | — | 3136 |
| FC + ReLU | 512 unidades | 512 |
| FC (salida) | una Q por acción | 5 |

**Variante Dueling:** después del Flatten, la red se divide en dos cabezas de 512 unidades. Una estima `V(s)` (1 salida) y la otra `A(s,a)` (5 salidas). Se combinan como `Q(s,a) = V(s) + A(s,a) − mean_a A(s,a)`; restar la media de las ventajas hace que la descomposición en V y A sea única.

Las convoluciones extraen la información espacial: posición de la rana, de los autos y de los troncos. Las capas densas convierten esas características en un valor por acción.

## 3. Algoritmo e hiperparámetros

DQN implementado a mano en PyTorch, sin bibliotecas de RL:
- Replay buffer circular en uint8.
- Red target con copia dura (*hard update*).
- Exploración ε-greedy con decaimiento lineal.
- Pérdida de Huber (`smooth_l1`) y recorte del gradiente a norma 10.
- Solo `terminated` corta el bootstrap. Un episodio que termina por límite de tiempo (`truncated`) no es un estado terminal real.

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| Tamaño del replay buffer | 50.000 | Cabe en la RAM de Colab (~2,8 GB en uint8) y es suficiente para decorrelacionar las muestras |
| Minibatch | 32 | Valor estándar de DQN en Atari |
| Learning rate | 1e-4 | [PENDIENTE: resultado del ajuste, si se prueba otro valor] |
| Optimizador | Adam | Más estable que RMSprop con lr pequeño [PENDIENTE: confirmar si se compara] |
| γ | 0,99 | Horizonte largo: cruzar requiere muchos pasos |
| Inicio del aprendizaje | 5.000 transiciones | Llenar el buffer antes de actualizar |
| Frecuencia de actualización de la Q-network | cada 4 pasos | Valor estándar de DQN en Atari |
| Frecuencia de actualización de la target | cada 2.000 pasos | [PENDIENTE: resultado del ajuste] |
| ε | 1,0 → 0,05 lineal en 100.000 pasos | Explorar en el primer tercio del presupuesto |
| Pasos totales | 300.000 | Presupuesto común a todos los agentes |

**Ajuste de hiperparámetros realizado:** [PENDIENTE: listar los valores probados y su efecto, o indicar que se usaron los valores por defecto].

## 4. Protocolo de evaluación

Cada 10.000 pasos se ejecuta la **política greedy** (ε = 0) durante **10 episodios** (semillas 1000–1009, máximo 5.000 pasos cada uno) y se registra el **retorno promedio**. También se registra el promedio de los últimos 100 episodios de entrenamiento (`train(100)`). Se guarda en Google Drive el checkpoint del mejor modelo según la evaluación greedy (`*_best.pt`), además del último (`*_latest.pt`) y el final (`*_final.pt`). El historial de evaluación de cada corrida se guarda como `<corrida>_hist.json`, y con él se generan las curvas y la tabla.

PPO y DDPG usan la misma función de evaluación, el mismo ambiente, el mismo preprocesamiento y el mismo presupuesto de pasos.

## 5. Extensiones de DQN

- **Double DQN:** el target pasa a ser `y = r + γ·Q_target(s', argmax_a Q_online(s', a))`. La red online elige la acción y la red target la evalúa, lo que reduce el sesgo de sobreestimación del `max`.
- **Dueling DQN:** la arquitectura de dos cabezas de la sección 2.

Cada extensión se entrena con exactamente los mismos hiperparámetros que el DQN base. Así, la diferencia en el resultado se puede atribuir a la extensión.

## 6. Resultados

![Curvas de retorno promedio](curvas_retorno.png)

[PENDIENTE: insertar `curvas_retorno.png` generado en Drive por la celda de gráficos.]

**DQN base (resultados reales):** se hicieron dos corridas con la misma configuración (`DEFAULT_CFG`, semilla 0, 300.000 pasos).

| Corrida | Retorno greedy | train(100) final | Tiempo |
|---|---|---|---|
| 1 | 1,0 en la primera evaluación → máximo 25,8 | 22,0 (desde 9,2) | ~1.114 s |
| 2 (la que está en Drive y se grafica) | final 30,6 | 22,67 | [PENDIENTE] |

- En la corrida 1, ambas curvas seguían subiendo al final del presupuesto, así que el agente no había convergido.
- Las dos corridas no dieron el mismo resultado pese a usar la misma semilla. [PENDIENTE: confirmar la causa; probablemente el no determinismo de las operaciones en GPU]. Esto muestra que hay variación entre corridas, y conviene considerarla al comparar agentes que difieren por pocos puntos.

### Tabla comparativa

| Agente | Mejor retorno greedy | Paso del mejor | Retorno greedy final | train(100) final | Tiempo |
|---|---|---|---|---|---|
| DQN (corrida 2) | [PENDIENTE] (≥ 30,6) | [PENDIENTE] | 30,6 | 22,67 | [PENDIENTE] |
| Double DQN | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| Dueling DQN | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| PPO | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| DDPG | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |

(La celda de gráficos imprime esta tabla y la guarda en `resumen_resultados.csv`.)

**Mejor agente DQN:** [PENDIENTE: entre base, Double y Dueling].

## 7. Comparación con PPO y DDPG

### Configuración

- **PPO (stable_baselines3):** `CnnPolicy` (misma CNN Nature), 8 ambientes en paralelo, `n_steps=128`, 4 épocas, batch 256, lr 2,5e-4, clip 0,1, coeficiente de entropía 0,01, γ = 0,99, λ_GAE = 0,95. Son los valores de referencia de rl-baselines3-zoo para Atari, sin ajuste adicional.
- **DDPG (stable_baselines3):**
  - Mismos buffer, batch, lr, γ, inicio del aprendizaje y frecuencia de actualización que el DQN; τ = 0,005.
  - Exploración con ruido gaussiano N(0, 0,3²) sobre la acción.
  - **Adaptación a acciones discretas:** DDPG requiere acciones continuas, porque su actor es determinista y se entrena con el gradiente ∂Q/∂a. El wrapper `DiscreteToBox` expone un espacio `Box(−1, 1, 5)`: el actor entrega un vector de 5 "preferencias" y el ambiente ejecuta la acción `argmax`.

### ¿Cuál tiene mejor desempeño?

[PENDIENTE: completar con la tabla y las curvas reales].

### ¿Por qué?

[PENDIENTE: contrastar con los resultados.] Antes de ver los resultados, estas son las hipótesis teóricas. Hay que confirmarlas o descartarlas con las curvas:

- **DDPG está en desventaja estructural.** El ambiente solo depende del `argmax` del vector de acción, así que la recompensa es constante por tramos respecto de la acción continua. El crítico debe aprender Q sobre un espacio continuo en el que la mayoría de los cambios pequeños no alteran la acción ejecutada, y el gradiente ∂Q/∂a que guía al actor es casi nulo o poco informativo. Además, si el actor satura (tanh en ±1), varias preferencias empatan y `argmax` elige siempre la primera.
- **DQN usa mejor cada muestra (off-policy).** Con un presupuesto fijo de 300.000 pasos, el replay buffer reutiliza cada transición muchas veces. PPO es *on-policy* y descarta cada lote después de 4 épocas, por lo que suele necesitar más pasos para igualar a DQN en Atari, aunque es más estable.
- **PPO puede explorar mejor.** Su política estocástica con bonificación de entropía podría ayudar en un ambiente donde avanzar hacia arriba tiene riesgo inmediato.

## 8. Conclusiones

[PENDIENTE: tras completar los resultados].

## Referencias

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature 518.
- van Hasselt, H., Guez, A., Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI.
- Wang, Z. et al. (2016). *Dueling Network Architectures for Deep Reinforcement Learning*. ICML.
- Schulman, J. et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
- Lillicrap, T. et al. (2016). *Continuous control with deep reinforcement learning* (DDPG). ICLR.
- Raffin, A. et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. JMLR 22.
