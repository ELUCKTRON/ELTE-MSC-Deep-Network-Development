class NestedIterator(object):
    def __init__(self, nestedList):
        """
        Initialize your data structure here.
        :type nestedList: List[NestedInteger]
        """
        # Put the initial list on the stack in reverse order
        self.stack = list(reversed(nestedList))

    def next(self):
        """
        :rtype: int
        """
        # hasNext() guarantees that an integer is on top
        if self.hasNext():
            return self.stack.pop().getInteger()
        raise StopIteration

    def hasNext(self):
        """
        :rtype: bool
        """
        while len(self.stack) > 0:
            # If the top is an integer, we are done
            if self.stack[-1].isInteger():
                return True
            
            # Otherwise take the list out and push its elements in reverse order
            lst = self.stack.pop().getList()
            for element in reversed(lst): 
                self.stack.append(element)
            
        return False