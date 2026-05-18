"""M/M/c queueing — verbatim port from the thesis project.

Returns the average wait-in-queue Wq (hours). Sentinel 9999.0 means the
system is unstable (rho >= 1).
"""

import math


def calculate_waiting_time(arrival_rate: float, service_rate: float, servers: int) -> float:
    if servers <= 0:
        return 9999.0
    c = int(servers)
    if service_rate <= 0:
        return 9999.0

    rho = arrival_rate / (c * service_rate)
    if rho >= 1.0:
        return 9999.0

    sum_part = sum((arrival_rate / service_rate) ** k / math.factorial(k) for k in range(c))
    last_term = ((arrival_rate / service_rate) ** c / math.factorial(c)) * (1 / (1 - rho))
    p0 = 1.0 / (sum_part + last_term)

    lq = (p0 * (arrival_rate / service_rate) ** c * rho) / (math.factorial(c) * (1 - rho) ** 2)
    if arrival_rate < 1e-6:
        return 0.0
    return lq / arrival_rate
