import numpy as np

obs_symbols = ['A', 'C', 'G', 'T']
obs_map = {s: i for i, s in enumerate(obs_symbols)}

def forward_unscaled(obs, states, pi, A, B):
    print("\nForward algorithm unscaled")

    N = len(states)
    T = len(obs)

    alpha = np.zeros((T, N))

    # Initialization
    print(f"\nt = 1, obs = {obs[0]}")
    o0 = obs_map[obs[0]]

    for i, s in enumerate(states):
        alpha[0, i] = pi[i] * B[s][o0]
        print(f"alpha[1]({s}) = {alpha[0, i]}")

    # Recursion
    for t in range(1, T):
        print(f"\nt = {t+1}, obs = {obs[t]}")
        ot = obs_map[obs[t]]

        for j, sj in enumerate(states):
            trans = 0.0
            for i, si in enumerate(states):
                val = alpha[t-1, i] * A[i, j]
                print(f"{si}->{sj}: {alpha[t-1,i]} * {A[i,j]} = {val}")
                trans += val

            alpha[t, j] = trans * B[sj][ot]
            print(f"alpha[{t+1}]({sj}) = {trans} * {B[sj][ot]} = {alpha[t,j]}")

    p_x = np.sum(alpha[-1])
    print("\nP(x) =", p_x)
    return alpha, p_x



def backward_scaled(obs, states, A, B, scale):
    print("\n=== BACKWARD ALGORITHM (SCALED) ===")

    N = len(states)
    T = len(obs)

    beta = np.zeros((T, N))
    beta[-1] = 1.0
    print(f"\nt = {T}, beta = [1.0 1.0]")

    for t in range(T-2, -1, -1):
        print(f"\nt = {t+1}, next obs = {obs[t+1]}")
        ot1 = obs_map[obs[t+1]]

        for i, si in enumerate(states):
            total = 0.0

            for j, sj in enumerate(states):
                val = A[i, j] * B[sj][ot1] * beta[t+1, j]
                print(f"{si}->{sj}: {A[i,j]} * {B[sj][ot1]} * {beta[t+1,j]} = {val}")
                total += val

            beta[t, i] = total / scale[t+1]
            print(f"beta[{t+1}]({si}) = {beta[t, i]}")

    return beta


states = ['R', 'P']

pi = np.array([0.5, 0.5])

A = np.array([[0.5, 0.5],
              [0.6, 0.4]])

# Emission dict: state -> [A, C, G, T]
B = {
    'R': [0.2, 0.3, 0.3, 0.2],
    'P': [0.3, 0.2, 0.2, 0.3]
}

obs = list("GGCA")

alpha, p_x = forward_unscaled(obs, states, pi, A, B)
#beta = backward_scaled(obs, states, A, B, scale)

