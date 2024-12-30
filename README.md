# Evolution of Custom Reward Functions in HighwayEnv

This README outlines the evolution of custom reward functions designed for reinforcement learning in the HighwayEnv environment. The objective was to improve the agent's driving behavior by iteratively refining reward functions.

---

## **Version 1 (V1): Initial Custom Reward Function**

### **Objective**
Encourage safe driving behavior, maintain optimal speed, and reward lane discipline.

### **Reward Components**
1. **Crash Penalty**
   - A penalty of -5 is applied if the agent crashes.
   
2. **Optimal Speed Reward**
   - Target speed set at 75% of the maximum speed.
   - A Gaussian-like reward function is used to encourage maintaining optimal speed.

3. **Lane Position Reward**
   - Rewards for staying in right-most lanes.
   - The farther from the right-most lane, the smaller the reward.

4. **Proximity to Other Vehicles**
   - Penalty increases exponentially as the distance to other vehicles decreases.

5. **Relative Speed Penalty**
   - Penalizes the agent for traveling faster than vehicles in proximity.

### **Results**
- **DQN and PPO:** Achieved rewards of ~201.
- **Observations:**
  - The agent showed safe driving behavior but avoided overtaking vehicles and often slowed down unnecessarily.

---

## **Version 2 (V2): Adjusted Proximity and Speed Encouragement**

### **Objective**
Encourage overtaking while maintaining safety and penalize the agent for unnecessary slowdowns.

### **Changes**
1. **Crash Penalty**
   - Increased to –15 to strongly discourage collisions.

2. **Clear Road Rewards**
   - Added a reward for speeding up when no car is in front.
   - Penalized the agent slightly for not accelerating on a clear road.

3. **Proximity and Relative Speed Adjustments**
   - Allowed the agent to travel faster than the vehicle ahead if safe.
   - Penalized unsafe proximity less harshly.

4. **Logs for Debugging**
   - Incorporated print statements to better understand proximity and speed-related penalties.

### **Results**
- The agent improved slightly in overtaking vehicles but still exhibited hesitance to speed up aggressively.
- Observed no significant overall improvement in performance metrics.

---

## **Version 3 (V3): Encouraging Lane Changes and Regulating Speed**

### **Objective**
Enhance lane-switching capabilities, balance speed regulation, and reduce collisions.

### **Changes**
1. **Lane Clearance Check**
   - Added a method to assess if adjacent lanes are clear for safe lane changes.
   - Rewarded switching to clearer lanes when the current lane is blocked.

2. **Lane Position Reward**
   - Increased rewards for staying in the right-most lane when clear.
   - Reduced penalties for being in non-rightmost lanes under blocked conditions.

3. **Speed Regulation**
   - Defined a desired speed range (20-30 units).
   - Rewarded maintaining speed within this range using a scaled reward factor.

4. **Collision Avoidance**
   - Adjusted penalties for unsafe proximity and collisions, aiming to balance lane changes and speed regulation.

### **Results**
- The agent:
  - Regulated speed more effectively than previous versions.
  - Demonstrated improved lane-changing behavior.
  - Continued to favor the right-most lane excessively.
- Collisions increased compared to V1 but decreased slightly from V2.

---

## **Future Directions**
1. **Encourage Safe Overtaking**
   - Introduce explicit rewards for successful overtaking without collisions.
   - Penalize prolonged trailing behind slower vehicles.

2. **Balance Lane Preferences**
   - Reduce bias toward the right-most lane.
   - Consider traffic dynamics in reward design to better balance lane-switching behavior.

3. **Dynamic Proximity Thresholds**
   - Adjust safe distance calculations dynamically based on relative speeds and traffic density.

4. **Debugging Tools**
   - Add more comprehensive logging for better diagnostics of agent behavior during training.

---

## **Conclusion**
Through iterative refinements, the agent has improved in regulating speed and performing lane changes. However, balancing overtaking behavior, collision avoidance, and lane preferences remains a challenge. Achieving an optimal balance between speed and collision avoidance proves to be particularly difficult, as it often feels like a trade-off. Prioritizing speed risks collisions, while focusing on collision avoidance compromises speed.