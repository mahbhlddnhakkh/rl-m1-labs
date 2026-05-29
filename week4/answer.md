# 1. DQN

DQN - расширение Q-learning для работы с большими или непрерывными пространствами состояний. 

Аппроксимируем Q(s, a) для всех действий.

$L = (Q(s_t, a_t) - \hat{Q}(s_t, a_t))^2$ с градиентным спуском: $w_{t+1} = w_t - \alpha \frac{\delta L}{\delta w}$

- Q-Learning: $\hat{Q}(s_t, a_t) = r + \gamma \max_{a'} Q(s_{t+1}, a')$
- SARSA: $\hat{Q}(s_t, a_t) = r + \gamma Q(s_{t+1}, a_{t+1})$
- Expected Value SARSA: $\hat{Q}(s_t, a_t) = r + \gamma \mathbb{E}_{a' \sim \pi(a|s) }Q(s_{t+1}, a_{t+1})$

# 2. Experience replay

Идея: сохранить несколько предыдущих взаимодействий <s, a, r, s'>. Поскольку у DQN последовательные состояния сильно коррелируют, градиентный спуск будет застревать при обучении. Также "забываются" старые взаимодействия.

Это работает для Q-Learning (off-policy). Но не подходит для SARSA или Expected Value SARSA (on-policy). Для них нужен маленький буфер (или вообще без него). Для on-policy лучше использовать параллельные сессии.

# 3. Target network

Для решения проблем движущейся цели в DQN используются также "замороженные" веса той же нейронной сети.

$$
L(\Theta) = \mathbb{E}_{s \sim S, a \sim A} [(Q(s, a, \Theta) - (r + \gamma \max_{a'} Q(s', a', \hat\Theta)))^2],
$$
где $\hat\Theta$ - "замороженные" веса, которые обновляются по некоторому правилу.

- Hard Target Network: $\hat\Theta$ обновляются каждые $n$ шагов и им присваиваются значения $\Theta$.
- Soft Target Network: $\hat\Theta$ обновляется на каждом шагу: $\hat\Theta = (1 - \alpha) \hat\Theta + \alpha \Theta$ (предпочтительное)

# 4. Double DQN

Для решения проблемы переоценки DQN вводится Double DQN. Его идея: использовать 2 незавивимых оценщика: $\Theta$ (наилучшее действие в текущем состоянии) и $\hat\Theta$ (оценка значения действия).

Но для DL итоговая формула таргета:

$$
y = r + \gamma Q(s', argmax_{a'} Q(s', a', \Theta), \hat{\Theta})
$$
