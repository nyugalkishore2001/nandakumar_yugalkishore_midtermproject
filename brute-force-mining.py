import pandas as pd
import time
import itertools

def read_data(filename):
    data = pd.read_csv(filename)
    col = [c for c in data.columns if "transaction" in c.lower()][-1]
    transactions = [[item.strip() for item in items.split(",")] for items in data[col]]
    return transactions

def get_unique_items(data):
    return sorted(set(itertools.chain.from_iterable(data)))

def get_support(transactions, itemset):
    count = sum(1 for trans in transactions if all(item in trans for item in itemset))
    return count / len(transactions)

def get_count(transactions, itemset):
    return sum(1 for t in transactions if all(i in t for i in itemset))

def generate_association_rules(transactions, frequent_itemsets, min_confidence):
    rules = []
    for itemset, support in frequent_itemsets:
        if len(itemset) < 2:
            continue
        for i in range(1, len(itemset)):
            for antecedent in itertools.combinations(itemset, i):
                consequent = tuple([x for x in itemset if x not in antecedent])
                ant_support = get_support(transactions, antecedent)
                conf = support / ant_support if ant_support > 0 else 0
                if conf >= min_confidence:
                    rules.append((list(antecedent), list(consequent), conf, support))
    return rules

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
    transactions = read_data(filename)
    all_items = get_unique_items(transactions)
    frequent_itemsets = []
    for k in range(1, len(all_items)+1):
        for combo in itertools.combinations(all_items, k):
            support = get_support(transactions, combo)
            if support >= min_support:
                frequent_itemsets.append((combo, support))
    
    association_rules = generate_association_rules(transactions, frequent_itemsets, min_confidence)
    
    print("\nFinal Association Rules:\n")
    if not association_rules:
        print("No rules found.\n")
    for idx, (antecedent, consequent, conf, support) in enumerate(association_rules, start=1):
        print(f"Rule {idx}: {antecedent} -> {consequent}")
        print(f"Confidence: {conf*100:.2f}%")
        print(f"Support: {support*100:.2f}%\n")
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    print(f"Execution time: {elapsed_time:.6f} seconds")    

if __name__ == "__main__":
    main()
