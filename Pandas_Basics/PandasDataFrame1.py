import pandas as pd

def main():
    Data = {
        "Name": ["Sagar","Amit","Pooja"],
        "Age" : [27,28,25],
        "City": ["Pune","Kolhapur","solapur"]
    }
    print(Data)
    print(type(Data))
    print(Data["Name"])

if __name__ =="__main__":
    main()