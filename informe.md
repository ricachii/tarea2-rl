# Tarea 2 — DQN y métodos del estado del arte en Frogger

Nicolas Ricciardi · Aprendizaje por Refuerzo · Diciembre 2026

> Borrador. Los números provienen de corridas reales en Google Colab; lo que falta está marcado [PENDIENTE].

## 1. Ambiente

- `ALE/Frogger-v5`, observación `rgb` (210×160×3). Preprocesamiento: escala de grises, 84×84 y pila de 4 frames (entrada `4×84×84`, uint8). Con un solo frame no se ve la velocidad de los vehículos; con 4 sí. Acciones: 5 discretas. No se modificaron el ambiente ni las recompensas.
- **Recompensas nativas:** el ambiente entrega solo 0 y +1 por paso. Esto difiere del enunciado (+1 al llegar, −0,5 al chocar y una pequeña señal por acercarse o alejarse): aquí no hay penalización explícita por choque ni señal de moldeo. El retorno de un episodio es la cantidad de +1 acumulados, por lo que los retornos de este informe (del orden de 20–30) no están en la escala del PDF.

## 2. Arquitectura de la red (CNN estilo Nature DQN)

Entrada 4×84×84 (÷255) → Conv 32@8×8 s4 + ReLU (32×20×20) → Conv 64@4×4 s2 + ReLU (64×9×9) → Conv 64@3×3 s1 + ReLU (64×7×7) → Flatten (3136) → FC 512 + ReLU → FC 5 (una Q por acción).

**Dueling:** tras el Flatten hay dos cabezas de 512 unidades: `V(s)` (1 salida) y `A(s,a)` (5 salidas), combinadas como `Q = V + A − mean(A)`. Restar la media hace única la descomposición.

## 3. Algoritmo e hiperparámetros

DQN implementado a mano en PyTorch: replay buffer circular, red target con copia dura, ε-greedy lineal, pérdida de Huber y recorte del gradiente (norma 10). Solo `terminated` corta el bootstrap, porque un término por tiempo no es un estado terminal real.

| Hiperparámetro | Valor | Hiperparámetro | Valor |
|---|---|---|---|
| Replay buffer | 50.000 | Optimizador / lr | Adam / 1e-4 |
| Minibatch | 32 | γ | 0,99 |
| Actualizar Q-network | cada 4 pasos | Inicio del aprendizaje | 5.000 transiciones |
| Actualizar target | cada 2.000 pasos | ε | 1,0 → 0,05 lineal en 100.000 pasos |
| Pasos totales | 300.000 | Semilla | 0 |

Se usó una única configuración con valores estándar de Atari; no se hizo una búsqueda sistemática de hiperparámetros [PENDIENTE: confirmar si se probó algún otro valor].

## 4. Extensiones y protocolo de evaluación

- **Double DQN:** la red online elige la acción de `s'` y la target la evalúa, lo que reduce la sobreestimación de Q del `max`.
- **Dueling DQN:** la arquitectura de la sección 2.
- Cada extensión se entrena con los mismos hiperparámetros que el DQN base, cambiando una sola opción.
- **Evaluación:** cada 10.000 pasos, política greedy (ε = 0) durante 10 episodios (semillas 1000–1009, máximo 5.000 pasos), y se registra el retorno promedio. Se guardan el mejor modelo (`*_best.pt`), el último y el final en Drive, junto con el historial (`*_hist.json`).

## 5. Resultados

![Curvas de retorno promedio](curvas_retorno.png)

[PENDIENTE: insertar `curvas_retorno.png` (se genera en Drive con la celda del gráfico).]

| Agente | Mejor greedy | Paso del mejor | Greedy final | train(100) final |
|---|---|---|---|---|
| DQN, corrida 2 (la graficada) | [PENDIENTE] (≥ 30,6) | [PENDIENTE] | 30,6 | 22,67 |
| DQN, corrida 1 | 25,8 | [PENDIENTE] | [PENDIENTE] | 22,0 |
| Double DQN | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| Dueling DQN | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| PPO | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |
| DDPG | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] | [PENDIENTE] |

**Variación entre corridas.** El DQN base se entrenó dos veces con la misma configuración y semilla. En la corrida 1 el retorno greedy subió de 1,0 a un máximo de 25,8 (≈1.114 s de entrenamiento). En la corrida 2 terminó en 30,6, es decir, al menos 4,8 puntos sobre el máximo de la corrida 1. En cambio, el promedio de entrenamiento `train(100)` fue casi igual (22,0 y 22,67). Dos corridas idénticas no dan el mismo resultado [PENDIENTE: confirmar la causa; probablemente el no determinismo de la GPU], y la evaluación de solo 10 episodios es ruidosa. Por eso diferencias de pocos puntos entre agentes no deben interpretarse como una mejora real sin repetir las corridas.

## 6. Comparación con PPO y DDPG (stable_baselines3)

Mismo ambiente, preprocesamiento, 300.000 pasos y evaluación greedy que el DQN, y la misma CNN Nature (`CnnPolicy`).
- **PPO:** 8 ambientes en paralelo, `n_steps=128`, 4 épocas, batch 256, lr 2,5e-4, clip 0,1, entropía 0,01, γ = 0,99 (valores de referencia de rl-baselines3-zoo para Atari, sin ajuste).
- **DDPG:** mismos buffer, batch, lr, γ y frecuencia de actualización que el DQN. Solo admite acciones continuas, así que el wrapper `DiscreteToBox` expone un `Box(−1, 1, 5)` y el ambiente ejecuta el `argmax`. La exploración es ruido gaussiano (σ = 0,3).

## 7. Análisis

**DQN, Double y Dueling.** [PENDIENTE: comparar con los resultados reales, tomando en cuenta la variación entre corridas de la sección 5.]

**¿Cuál rinde mejor y por qué?** [PENDIENTE: completar con los resultados de PPO y DDPG.] Hipótesis a contrastar con las curvas:
- **DDPG parte en desventaja.** El ambiente solo depende del `argmax` del vector, así que la recompensa es constante por tramos respecto de la acción continua. El gradiente ∂Q/∂a que guía al actor aporta poca información, y si el actor satura en ±1 el `argmax` empata y elige siempre la primera acción.
- **DQN aprovecha mejor cada muestra.** Es *off-policy*: el replay buffer reutiliza cada transición muchas veces, lo que ayuda con un presupuesto fijo de 300.000 pasos. PPO es *on-policy* y descarta cada lote tras 4 épocas, por lo que suele necesitar más pasos en Atari.

## 8. Conclusiones

[PENDIENTE: tras completar los resultados.]
