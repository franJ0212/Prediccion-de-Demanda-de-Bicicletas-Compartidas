
import pandas as pd

def get_monthly_split_masks(index):
    last_month = index.max().to_period("M")
    valid_month = (last_month - 1)
    
    test_mask = (index.to_period("M") == last_month)
    valid_mask = (index.to_period("M") == valid_month)
    train_mask = ~(valid_mask | test_mask)
    
    return train_mask, valid_mask, test_mask
