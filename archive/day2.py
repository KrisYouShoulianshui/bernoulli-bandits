import numpy as np
rng = np.random.default_rng(50)
u = rng.random(1000)
print(u.shape)
print(u[0:10])
x = []
for i in range(1000):
    if u[i] > 0.3:
        x.append(1)
    else:
        x.append(0)
x = np.array(x)
print(x)
print(sum(x))
print(np.mean(x))
print(np.var(x))
# readings = np.array([2.0, 4.0, 9.0])
# print(readings.shape)
# print(readings.ndim)
# print(readings[2])
# print(readings[1:])
# print(readings - 0.5)
# print(np.mean(readings))
# print(np.var(readings))
