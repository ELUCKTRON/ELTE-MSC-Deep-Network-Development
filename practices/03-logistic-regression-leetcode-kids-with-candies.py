import numpy as np

def solution(candies, extraCandies):
    """
        :type candies: List[int]
        :type extraCandies: int
        :rtype: List[bool]
        """
    if(len(candies) < 1):
        return []
        
    return ((np.array(candies) + extraCandies) >= np.max(candies)).tolist()
    
    
l = [2,3,5,1,3]
o = [True,True,True,False,True]

print(solution(l, 3))
print(o)