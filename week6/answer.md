# 1. Policy gradient

В DQN, Q-Learning и тд сложнее вычислять точные Q значения, чем просто выбирать оптимальное действие. Оптимизировать политику можно и без вычисления Q.

Цель: максимизировать ожидаемый дисконтированный доход:
$$
J = \mathbb{E}_{s \sim p(s), a \sim \pi_\theta (s | a), ...} R(s, a, s', a', ...)
$$

Проблематично вычислить $\nabla_\theta J$.

Logderivative trick:

$$
\pi \nabla \log_\theta \pi (z) = \nabla \pi_\theta (z)
$$

$\nabla J = \mathbb{E}_{s ~ d(s), a ~ \pi(a | obs(s))} \nabla \log \pi(a | s) Q(s, a)$ - несмещённая оценка градиента.



# 2. REINFORCE

Это базовых Монте-Карло алгоритм Policy Gradient. Так, как $Q(s, a)$ неизхвестна, она заменяется на вознаграждения, полученные за N сессий:
$$
\nabla J \approx \frac{1}{N} \sum_{i = 0}^{N} \nabla \log \pi_\theta (a | s) R(s, a)
$$

Аналогично для дисконтирующего случая:
$$
\nabla J \approx \frac{1}{N} \sum_{i = 0}^{N} \nabla \log \pi_\theta (a | s) G_t
$$

Градиентный спуск: $\theta_{i+1} = \theta_i + \alpha \nabla J$

Но есть проблема. Оценка через $G_t$ очень шумная, что накапливается в процессе обучения. Можно снизить разброс, не смещая градиент с помощью базисной функции (baseline) $b(s)$:
$$
\nabla J = \mathbb{E}_{s \sim p(s), a \sim \pi_\theta(a | s)} \nabla \log \pi_\theta (a | s) (Q(s, a) - b(s)) 
$$

# 3. Actor-critic

Actor-critic - это гибрид, объединяющий Value-Based ($V(s)$) и Policy-Based ($\pi_\theta(a|s)$).

В методе 2 компонента:
- Actor ($\pi_\theta(a | S)$) - отвечает за выбор действия и обновляется через Policy Gradient
- Critic ($V_\theta(s)$) - предсказывает ожидаемый возврат из состояния и служит baseline для Actor.
- Происходит замена $Q(s, a)$ и $G_t$ на преимущество (Advantage) $A(s, a)$.

$$
A(s, a) = Q(s, a) - V(s)\\
Q(s, a) = r + \gamma V(s')\\
A(s, a) = r + \gamma V(s') - V(s)\\
\nabla J_{Actor} \approx \frac{1}{N} \sum_{i = 0}^N \sum_{s, a \in z_i} \nabla \log \pi_\theta (a | s) A(s, a)\ \text{(Improve policy)}\\
L_{Critic} \approx \frac{1}{N} \sum_{i = 0}^N \sum_{s, a \in z_i} (V_{\theta}(s) - [r + \gamma V(s')])^2\ \text{(Improve value)}
$$

Ошибки Critic'а менее критичны, Actor всё-равно сойдётся к хорошей политике.
