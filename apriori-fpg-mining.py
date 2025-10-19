import pandas as pd
import time
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

def read_data(filename):
    df = pd.read_csv(filename)
    col = [c for c in df.columns if "item" in c.lower() or "transaction" in c.lower()][-1]
    transactions = [[item.strip() for item in items.split(",")] for items in df[col]]
    return transactions

def to_one_hot(transactions):
    items = sorted(set(item for t in transactions for item in t))
    rows = []
    for t in transactions:
        rows.append({item: (item in t) for item in items})
    return pd.DataFrame(rows)

def print_rules(rules, algorithm_name):
    print(f"\nFinal Association Rules ({algorithm_name}):\n")
    if rules.empty:
        print("No rules found.\n")
        return
    for i, rule in enumerate(rules.itertuples(), start=1):
        ant = list(rule.antecedents)
        cons = list(rule.consequents)
        print(f"Rule {i}: {ant} -> {cons}")
        print(f"Confidence: {rule.confidence*100:.2f}%")
        print(f"Support: {rule.support*100:.2f}%\n")
        
def run_algorithms(filename, min_support, min_confidence,start_time):
    transactions = read_data(filename)
    df_hot = to_one_hot(transactions)

    apriori_result = apriori(df_hot, min_support=min_support, use_colnames=True)
    apriori_rules = association_rules(apriori_result, metric="confidence", min_threshold=min_confidence)
    print_rules(apriori_rules, "Apriori")

    fpgrowth_result = fpgrowth(df_hot, min_support=min_support, use_colnames=True)
    fpgrowth_rules = association_rules(fpgrowth_result, metric="confidence", min_threshold=min_confidence)    
    print_rules(fpgrowth_rules, "FP-Growth")
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Execution time: {elapsed_time:.6f} seconds")

def main():
    start_time = time.perf_counter()
    datasets = [
        "amazon_transactions.csv",
        "bestbuy_transactions.csv",
        "kmart_transactions.csv",
        "nike_transactions.csv",
        "grocery_transactions.csv"
    ]
    print("Choose dataset:")
    
    for i in range(1,len(datasets)+1):
        print(f"{i}:{datasets[i-1]}")
    while True:
        try:
            choice = int(input('Enter the dataset number:'))
            if choice < 1 or choice > len(datasets):
                print('Enter a proper number')
            else:
                break
        except(ValueError):
            print('Invalid Input, Enter a number')    
            
    while True:
        try:
            min_support = float(input("Enter minimum support (1-100): ")) / 100
            if min_support < 0 or min_support > 100:
                print('Enter support between 0-100 only')
            else:
                break
        except(ValueError):
            print('Invalid Input, Enter a number between 0-100')

    while True:
        try:
            min_confidence = float(input("Enter minimum confidence (1-100): ")) / 100
            if min_confidence < 0 or min_confidence > 100:
                print('Enter support between 0-100 only')
            else:
                break
        except(ValueError):
            print('Invalid Input, Enter a number between 0-100')           
        
    filename = datasets[choice-1]
    run_algorithms(filename, min_support, min_confidence,start_time)

if __name__ == "__main__":
    main()
