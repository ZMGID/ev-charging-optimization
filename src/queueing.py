import math

def calculate_waiting_time(arrival_rate, service_rate, servers):
    """
    Calculate average waiting time in queue (Wq) for M/M/c queue.
    
    Args:
        arrival_rate (float): Lambda (cars/hour)
        service_rate (float): Mu (cars/hour per server)
        servers (int): c (number of piles)
    
    Returns:
        float: Average waiting time (hours). 
               Returns a large penalty if system is unstable (rho >= 1).
    """
    if servers <= 0:
        return 9999.0 # Impossible
        
    c = int(servers)
    # Check for zero service rate to avoid division by zero
    if service_rate <= 0:
         return 9999.0

    rho = arrival_rate / (c * service_rate)
    
    if rho >= 1.0:
        return 9999.0 # Unstable system (Queue grows infinitely)
    
    # Calculate P0 (Probability of 0 items in system)
    sum_part = sum([(arrival_rate / service_rate)**k / math.factorial(k) for k in range(c)])
    last_term = ((arrival_rate / service_rate)**c / math.factorial(c)) * (1 / (1 - rho))
    p0 = 1.0 / (sum_part + last_term)
    
    # Calculate Lq (Average queue length)
    lq = (p0 * (arrival_rate / service_rate)**c * rho) / (math.factorial(c) * (1 - rho)**2)
    
    # Calculate Wq (Average waiting time in queue) = Lq / Lambda
    # If Lambda is essentially 0, Wq is 0
    if arrival_rate < 1e-6:
        return 0.0
        
    wq = lq / arrival_rate
    
    return wq
