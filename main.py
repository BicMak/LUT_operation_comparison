import numpy as np
import time
from numpy.random import normal, seed, rand, uniform, randint


seed(23032)

class LUToperation:
    def __init__(self,table_size):
        self.table_size = table_size
        self.exp_index = np.linspace(-10., 10., table_size)
        self.tri_index = np.linspace(-1*np.pi, np.pi, table_size)

        self.exp_table = np.exp(self.exp_index)
        self.sin_table = np.sin(self.tri_index)

    def exp_LUT(self,x):
        min_val = -10
        max_val = 10
        
        index = ((x - min_val) / (max_val - min_val)) * (self.table_size - 1)
        index = np.clip(index, 0, self.table_size - 1).astype(int)
        return self.exp_table[index]

    def exp_inter(self,x):
        return np.interp(x, self.exp_index, self.exp_table)


    def sine(self,x):
        return np.interp(x, self.tri_index, self.sin_table)


def main():
    test_rand = np.random.uniform(low=-10, high=10, size=(10000, 10000))    
    
    
    #1. table 연산
    for i in [10,100,1000,5000,10000]:
        for j in [10,100,1000,5000,10000]:  
            print(f"사이즈 크기 {i} * {i}")
            print(f"테이블 element : {j}")

            LUT_oper = LUToperation(table_size=j)
            test_rand = np.random.uniform(low=-10, high=10, size=(i, i))    
            start_time_lut = time.time()
            result1 = LUT_oper.exp_LUT(test_rand)
            end_time_lut = time.time()
            
            elapsed_time_lut = end_time_lut - start_time_lut
            print(f"LUT 연산 시간: {elapsed_time_lut:.6f} 초")
            
            #2. exp 연산
            start_time_lut = time.time()
            result2 = LUT_oper.exp_inter(test_rand)
            end_time_lut = time.time()
            elapsed_time_lut = end_time_lut - start_time_lut
            print(f"LUT+interpolation 연산 시간: {elapsed_time_lut:.6f} 초")


            #3. exp 연산
            start_time_lut = time.time()
            result3 = np.exp(test_rand)
            end_time_lut = time.time()

            elapsed_time_lut = end_time_lut - start_time_lut
            print(f"EXP 연산 시간: {elapsed_time_lut:.6f} 초")

            #3. loss 계산
            loss = np.sqrt(np.mean((result3 - result1)**2))
            print(f"LUT vs exp loss: {loss:.6f} ")
            loss = np.sqrt(np.mean((result3 - result2)**2))
            print(f"LUT+interpolation vs exp loss: {loss:.6f} ")
            print()  # 빈 줄 추가

if __name__ == "__main__":
    main()
        
        