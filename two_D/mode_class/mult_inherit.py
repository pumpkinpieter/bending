#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 17 17:57:32 2022

@author: pv
"""

#!/usr/bin/env python2


class First(object):
    def __init__(self):
        print("First(): entering")
        super(First, self).__init__()
        print("First(): exiting")


class Second(object):
    def __init__(self):
        print("Second(): entering")
        super(Second, self).__init__()
        print("Second(): exiting")


class Third(First, Second):
    def __init__(self, first, second):
        print("Third(): entering")
        self.first = first
        self.second = second
        super(Third, self).__init__()
        print("Third(): exiting")


class A():
    def __init__(self):
        if not hasattr(self, 'b'):
            print('no attribute b')
        else:
            print('has attribute b')


class B(A):
    def __init__(self, b):
        self.b = b
        super().__init__()


class C():
    def __init__(self, a):
        self.c = a


class D(C):
    def __init__(self, a):
        self.a = a
        super().__init__(a)
