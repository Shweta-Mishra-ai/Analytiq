"""tests/_sample_files.py — tables with the column names people really have.

Each has the headers of a well-known public data set or of an everyday export
(a GST register, a Tally ledger, a bank statement) and values of pure chance.
So whatever is said about them beyond a plain description is false, and what
kind of business each is about is known. Not a test file itself.

The seeds are ones where chance itself stayed quiet: each check sees a
difference in about one random table in a hundred, and there are 57 tables.
"""

import numpy as np
import pandas as pd

N = 1200


def _tools(seed):
    r = np.random.default_rng(seed)

    def pick(*values, p=None):
        return r.choice(list(values), N, p=p)

    def g(mean, k=4):
        return r.gamma(k, mean / k, N).round(2)

    def i(low, high):
        return r.integers(low, high, N)

    def d(start="2023-01-01", days=700):
        return pd.Timestamp(start) + pd.to_timedelta(r.integers(0, days, N), "D")

    def yes(share):
        return pick("Yes", "No", p=[share, 1 - share])

    def ids(prefix):
        return [f"{prefix}{x}" for x in range(10000, 10000 + N)]

    return r, pick, g, i, d, yes, ids


def _public_data_sets():
    r, pick, g, i, d, yes, ids = _tools(11)
    F = {}
    F["ibm_hr"] = dict(
        Age=i(18, 60),
        Attrition=yes(0.16),
        BusinessTravel=pick("Rarely", "Often", "Never"),
        DailyRate=i(100, 1500),
        Department=pick("Sales", "R&D", "HR"),
        DistanceFromHome=i(1, 30),
        EducationField=pick("Life", "Medical", "Tech"),
        JobSatisfaction=i(1, 5),
        MonthlyIncome=g(6500),
        MonthlyRate=i(2000, 27000),
        NumCompaniesWorked=i(0, 10),
        OverTime=yes(0.28),
        PercentSalaryHike=i(11, 26),
        TotalWorkingYears=i(0, 40),
        YearsAtCompany=i(0, 30),
        YearsSinceLastPromotion=i(0, 15),
    )
    F["staff_no_dept"] = dict(
        code=pick("A", "B"),
        Age=i(18, 60),
        MonthlyIncome=g(6500),
        OverTime=yes(0.3),
        Attrition=yes(0.16),
    )
    F["superstore"] = {
        "Order ID": ids("CA-"),
        "Order Date": d(),
        "Ship Date": d(),
        "Ship Mode": pick("First", "Second", "Same Day"),
        "Customer Name": pick(*[f"Cust {x}" for x in range(200)]),
        "Segment": pick("Consumer", "Corporate", "Home"),
        "City": pick(*[f"City{x}" for x in range(30)]),
        "Region": pick("N", "S", "E", "W"),
        "Category": pick("Tech", "Office", "Furniture"),
        "Sub-Category": pick(*[f"Sub{x}" for x in range(12)]),
        "Sales": g(230, 1),
        "Quantity": i(1, 10),
        "Discount": pick(0, 0.1, 0.2, 0.3),
        "Profit": r.normal(28, 90, N).round(2),
    }
    F["supermarket"] = {
        "Invoice ID": ids("I"),
        "Branch": pick("A", "B", "C"),
        "Customer type": pick("Member", "Normal"),
        "Gender": pick("Male", "Female"),
        "Product line": pick("Food", "Health", "Sports", "Home"),
        "Unit price": g(55),
        "Quantity": i(1, 11),
        "Tax 5%": g(15),
        "Total": g(320),
        "Date": d(days=90),
        "Payment": pick("Cash", "Ewallet", "Card"),
        "cogs": g(300),
        "gross income": g(15),
        "Rating": r.uniform(4, 10, N).round(1),
    }
    F["telco"] = dict(
        customerID=ids("C"),
        gender=pick("M", "F"),
        SeniorCitizen=i(0, 2),
        Partner=yes(0.5),
        tenure=i(0, 72),
        PhoneService=yes(0.9),
        InternetService=pick("DSL", "Fiber", "No"),
        Contract=pick("Month-to-month", "One year", "Two year"),
        PaperlessBilling=yes(0.6),
        PaymentMethod=pick("Check", "Card", "Bank"),
        MonthlyCharges=g(65),
        TotalCharges=g(2200, 2),
        Churn=yes(0.26),
    )
    F["flights"] = dict(
        flight_date=d(),
        carrier=pick("AI", "6E", "UK"),
        origin=pick("DEL", "BOM", "BLR"),
        dest=pick("MAA", "CCU", "HYD"),
        status=pick("On time", "Delayed", "Cancelled"),
        dep_delay=g(12, 1),
        arr_delay=g(9, 1),
        air_time=i(60, 300),
        distance=i(200, 2500),
    )
    F["houses"] = {
        "Area": i(500, 4000),
        "BedroomAbvGr": i(1, 6),
        "YearBuilt": i(1900, 2010),
        "YrSold": i(2006, 2011),
        "MoSold": i(1, 13),
        "Neighborhood": pick(*[f"N{x}" for x in range(15)]),
        "SaleCondition": pick("Normal", "Partial"),
        "SalePrice": g(180000),
        "OverallQual": i(1, 11),
    }
    F["bank_marketing"] = dict(
        age=i(18, 80),
        job=pick("admin", "tech", "services"),
        marital=pick("single", "married"),
        default=yes(0.02),
        balance=g(1300, 1),
        housing=yes(0.5),
        loan=yes(0.16),
        contact=pick("cellular", "telephone"),
        day=i(1, 32),
        month=pick("jan", "feb", "mar", "apr", "may", "jun"),
        duration=g(260, 1),
        campaign=i(1, 10),
        previous=i(0, 5),
        deposit=yes(0.12),
    )
    F["credit_default"] = dict(
        ID=np.arange(1, N + 1),
        LIMIT_BAL=g(160000),
        SEX=i(1, 3),
        EDUCATION=i(1, 5),
        MARRIAGE=i(1, 4),
        AGE=i(21, 70),
        PAY_0=i(-2, 9),
        **{f"BILL_AMT{k}": g(50000, 1) for k in range(1, 7)},
        **{f"PAY_AMT{k}": g(5000, 1) for k in range(1, 7)},
        default_payment_next_month=r.binomial(1, 0.22, N),
    )
    F["titanic"] = dict(
        PassengerId=np.arange(1, N + 1),
        Survived=r.binomial(1, 0.38, N),
        Pclass=i(1, 4),
        Name=ids("Mr "),
        Sex=pick("male", "female"),
        Age=i(1, 80),
        SibSp=i(0, 5),
        Fare=g(32, 1),
        Embarked=pick("S", "C", "Q"),
    )
    F["insurance"] = dict(
        age=i(18, 64),
        sex=pick("male", "female"),
        bmi=r.normal(30, 6, N).round(1),
        children=i(0, 5),
        smoker=yes(0.2),
        region=pick("NE", "NW", "SE", "SW"),
        charges=g(13000, 1.5),
    )
    F["students"] = {
        "gender": pick("male", "female"),
        "parental level of education": pick("high school", "bachelor", "master"),
        "lunch": pick("standard", "free"),
        "test preparation course": pick("none", "completed"),
        "math score": i(20, 100),
        "reading score": i(20, 100),
        "writing score": i(20, 100),
    }
    F["census_income"] = {
        "age": i(17, 80),
        "workclass": pick("Private", "Gov", "Self"),
        "education": pick("HS", "BA", "MA"),
        "occupation": pick("Sales", "Craft", "Exec"),
        "capital-gain": g(1000, 0.2),
        "hours-per-week": i(20, 60),
        "native-country": pick("US", "India", "Mexico"),
        "income": pick("<=50K", ">50K", p=[0.76, 0.24]),
    }
    F["hospital"] = dict(
        patient_id=ids("P"),
        admission_date=d(),
        discharge_date=d(),
        age=i(1, 95),
        department=pick("Cardiology", "Ortho", "ENT"),
        length_of_stay=i(1, 20),
        num_procedures=i(0, 6),
        readmitted=yes(0.12),
        bill_amount=g(45000, 2),
        insurance_type=pick("Private", "Govt"),
        doctor=pick(*[f"Dr {x}" for x in range(12)]),
    )
    F["rossmann"] = dict(
        Store=i(1, 40),
        DayOfWeek=i(1, 8),
        Date=d(),
        Sales=g(5800),
        Customers=i(100, 1500),
        Open=r.binomial(1, 0.9, N),
        Promo=r.binomial(1, 0.4, N),
        StateHoliday=pick("0", "a", "b"),
        SchoolHoliday=r.binomial(1, 0.2, N),
    )
    F["amazon"] = dict(
        product_id=ids("B0"),
        product_name=ids("Item "),
        category=pick("Electronics", "Home", "Office"),
        discounted_price=g(900, 2),
        actual_price=g(1800, 2),
        discount_percentage=i(5, 80),
        rating=r.uniform(3, 5, N).round(1),
        rating_count=i(5, 40000),
    )
    F["airbnb"] = dict(
        id=np.arange(5000, 5000 + N),
        name=ids("Flat "),
        host_name=pick(*[f"H{x}" for x in range(300)]),
        neighbourhood_group=pick("Queens", "Bronx", "Brooklyn"),
        room_type=pick("Entire", "Private"),
        price=g(150, 2),
        minimum_nights=i(1, 30),
        number_of_reviews=i(0, 200),
        last_review=d(),
        reviews_per_month=g(1.4, 1),
        availability_365=i(0, 366),
    )
    F["pnl_monthly"] = dict(
        month=pd.date_range("2015-01-01", periods=96, freq="MS"),
        revenue=r.gamma(200, 5000, 96).round(),
        cogs=r.gamma(200, 3000, 96).round(),
        opex=r.gamma(200, 1200, 96).round(),
    )
    F["pnl_month_names"] = dict(
        Month=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        * 3,
        Year=[2021] * 12 + [2022] * 12 + [2023] * 12,
        Revenue=(100000 + 1500 * np.arange(36) + r.normal(0, 2000, 36)).round(),
        Cost=(70000 + 900 * np.arange(36) + r.normal(0, 1500, 36)).round(),
    )
    F["household"] = dict(
        Mthly_HH_Income=g(41000),
        Mthly_HH_Expense=g(18000),
        No_of_Fly_Members=i(1, 8),
        Emi_or_Rent_Amt=g(3000, 1),
        Highest_Qualified_Member=pick("Graduate", "Under-Graduate", "Illiterate"),
    )
    F["loans"] = dict(
        Loan_ID=ids("LP"),
        Gender=pick("Male", "Female"),
        Dependents=pick("0", "1", "2", "3+"),
        Self_Employed=yes(0.14),
        ApplicantIncome=g(5400),
        CoapplicantIncome=g(1600, 1),
        LoanAmount=g(146),
        Loan_Amount_Term=pick(180, 360),
        Credit_History=r.binomial(1, 0.84, N),
        Property_Area=pick("Urban", "Rural"),
        Loan_Status=pick("Y", "N"),
    )
    F["tickets"] = dict(
        ticket_id=ids("T"),
        created_at=d(),
        resolved_at=d(),
        agent=pick(*[f"Ag{x}" for x in range(9)]),
        channel=pick("email", "chat", "phone"),
        priority=pick("low", "high"),
        status=pick("open", "closed"),
        first_response_minutes=g(40, 1),
        csat_score=i(1, 6),
        reopened=yes(0.1),
    )
    F["food_delivery"] = dict(
        Order_ID=ids("O"),
        Delivery_person_Age=i(18, 45),
        Delivery_person_Ratings=r.uniform(3, 5, N).round(1),
        Order_Date=d(days=60),
        Weather=pick("Sunny", "Fog"),
        Road_traffic_density=pick("Low", "Jam", "High"),
        Type_of_order=pick("Snack", "Meal"),
        multiple_deliveries=i(0, 4),
        Festival=yes(0.05),
        City=pick("Metro", "Urban"),
        Time_taken_min=i(10, 55),
    )
    F["web_sessions"] = dict(
        session_id=ids("s"),
        timestamp=d(),
        device=pick("mobile", "desktop"),
        landing_page=pick("/a", "/b", "/c"),
        window_width=i(320, 1900),
        pages_viewed=i(1, 12),
        session_seconds=g(180, 1),
        repeat_visitor=yes(0.4),
        converted=yes(0.03),
        update_count=i(0, 6),
    )
    F["factory"] = dict(
        batch_no=ids("B"),
        machine=pick("M1", "M2", "M3"),
        operator=pick(*[f"Op{x}" for x in range(8)]),
        temperature=r.normal(180, 6, N).round(1),
        pressure=r.normal(30, 2, N).round(2),
        defects=r.poisson(1.2, N),
        produced_on=d(),
        passed=yes(0.95),
    )
    return F


def _everyday_exports():
    r, pick, g, i, d, yes, ids = _tools(15)
    F = {}
    u, up, uc = (
        i(1, 9000),
        pick(9.33, 47.45, 81.73, 154.06, 205.7, 437.2, 668.27),
        pick(6.92, 31.79, 56.67, 90.93, 117.11, 263.33, 502.54),
    )
    F["sales_records"] = {
        "Region": pick("Asia", "Europe", "Africa", "Oceania"),
        "Country": pick(*[f"C{x}" for x in range(50)]),
        "Item Type": pick("Fruits", "Meat", "Cereal", "Snacks", "Clothes"),
        "Sales Channel": pick("Online", "Offline"),
        "Order Priority": pick("H", "M", "L", "C"),
        "Order Date": d(),
        "Order ID": r.permutation(np.arange(100000000, 100000000 + N)),
        "Ship Date": d(),
        "Units Sold": u,
        "Unit Price": up,
        "Unit Cost": uc,
        "Total Revenue": (u * up).round(2),
        "Total Cost": (u * uc).round(2),
        "Total Profit": (u * (up - uc)).round(2),
    }
    F["bankchurners"] = dict(
        CLIENTNUM=np.arange(708082083, 708082083 + N),
        Attrition_Flag=pick("Existing Customer", "Attrited Customer", p=[0.84, 0.16]),
        Customer_Age=i(26, 73),
        Gender=pick("M", "F"),
        Dependent_count=i(0, 6),
        Education_Level=pick("Graduate", "High School", "Unknown"),
        Marital_Status=pick("Married", "Single"),
        Income_Category=pick("Less than $40K", "$40K - $60K", "$120K +"),
        Card_Category=pick("Blue", "Silver"),
        Months_on_book=i(13, 57),
        Credit_Limit=g(8600, 1),
        Total_Revolving_Bal=i(0, 2518),
        Total_Trans_Amt=g(4400),
        Total_Trans_Ct=i(10, 139),
        Avg_Utilization_Ratio=r.uniform(0, 1, N).round(3),
    )
    F["paysim"] = dict(
        step=i(1, 744),
        type=pick("PAYMENT", "TRANSFER", "CASH_OUT"),
        amount=g(180000, 0.6),
        nameOrig=ids("C"),
        oldbalanceOrg=g(830000, 0.5),
        newbalanceOrig=g(850000, 0.5),
        nameDest=ids("M"),
        isFraud=r.binomial(1, 0.02, N),
    )
    F["bank_statement"] = {
        "Date": d(),
        "Narration": ids("UPI/"),
        "Chq./Ref.No.": ids("0000"),
        "Withdrawal Amt.": g(4000, 0.7),
        "Deposit Amt.": g(9000, 0.5),
        "Closing Balance": g(150000),
    }
    F["marks"] = {
        "Roll No": np.arange(1, N + 1),
        "Student Name": ids("S"),
        "Class": pick("9A", "9B", "10A"),
        "Maths": i(10, 100),
        "Science": i(20, 100),
        "English": i(30, 100),
        "Total": i(90, 300),
        "Percentage": r.uniform(30, 98, N).round(1),
        "Result": pick("Pass", "Fail", p=[0.9, 0.1]),
    }
    F["procurement"] = {
        "PO Number": ids("PO"),
        "PO Date": d(),
        "Supplier": pick(*[f"Sup{x}" for x in range(25)]),
        "Item Category": pick("Raw", "Pack", "MRO"),
        "Quantity": i(1, 500),
        "Unit Price": g(80),
        "Total Amount": g(20000, 1),
        "Delivery Date": d(),
        "Defective Units": r.poisson(3, N),
    }
    F["videogames"] = dict(
        Rank=np.arange(1, N + 1),
        Name=ids("Game "),
        Platform=pick("PS4", "X360", "Wii"),
        Year=i(1995, 2017),
        Genre=pick("Action", "Sports", "RPG"),
        Publisher=pick(*[f"P{x}" for x in range(30)]),
        NA_Sales=g(0.26, 0.7),
        EU_Sales=g(0.15, 0.7),
        JP_Sales=g(0.08, 0.7),
        Global_Sales=g(0.54, 0.7),
    )
    F["walmart"] = dict(
        Store=i(1, 46),
        Date=d(),
        Weekly_Sales=g(1046964),
        Holiday_Flag=r.binomial(1, 0.07, N),
        Temperature=r.normal(60, 18, N).round(2),
        Fuel_Price=r.normal(3.3, 0.4, N).round(3),
        CPI=r.normal(171, 39, N).round(3),
        Unemployment=r.normal(8, 1.8, N).round(3),
    )
    F["tips"] = dict(
        total_bill=g(19.8),
        tip=g(3),
        sex=pick("Male", "Female"),
        smoker=pick("Yes", "No"),
        day=pick("Thur", "Fri", "Sat", "Sun"),
        time=pick("Lunch", "Dinner"),
        size=i(1, 7),
    )
    F["customers_dob"] = {
        "customer_id": i(1, 400),
        "date_of_birth": d("1950-01-01", 18000),
        "order_date": d(),
        "city": pick("Pune", "Delhi"),
        "order_value": g(900),
    }
    F["b2b_leads"] = dict(
        LeadID=ids("L"),
        Company=ids("Co "),
        Industry=pick("IT", "Pharma", "Retail"),
        Employees=i(5, 5000),
        AnnualRevenue=g(4e6, 1),
        LeadSource=pick("Web", "Event", "Referral"),
        Status=pick("New", "Contacted", "Qualified"),
        CreatedDate=d(),
    )
    F["online_retail"] = dict(
        InvoiceNo=i(536365, 536900),
        StockCode=pick(*[f"85{x}A" for x in range(100, 190)]),
        Description=pick(*[f"MUG {x}" for x in range(90)]),
        Quantity=i(1, 30),
        InvoiceDate=d(),
        UnitPrice=g(4),
        CustomerID=i(12346, 12800),
        Country=pick("United Kingdom", "France", "Germany", p=[0.9, 0.05, 0.05]),
    )
    F["hr_kaggle"] = dict(
        satisfaction_level=r.uniform(0.09, 1, N).round(2),
        last_evaluation=r.uniform(0.36, 1, N).round(2),
        number_project=i(2, 8),
        average_montly_hours=i(96, 311),
        time_spend_company=i(2, 11),
        Work_accident=r.binomial(1, 0.14, N),
        left=r.binomial(1, 0.24, N),
        promotion_last_5years=r.binomial(1, 0.02, N),
        sales=pick("sales", "technical", "support", "IT"),
        salary=pick("low", "medium", "high"),
    )
    F["hr_v14"] = dict(
        Employee_Name=ids("E"),
        EmpID=np.arange(1, N + 1),
        Termd=r.binomial(1, 0.33, N),
        Salary=g(69000, 9),
        Position=pick("Tech I", "Tech II", "Manager"),
        State=pick("MA", "CT"),
        DateofHire=d("2010-01-01", 3000),
        Department=pick("Production", "IT", "Sales"),
        ManagerName=pick(*[f"M{x}" for x in range(12)]),
        RecruitmentSource=pick("LinkedIn", "Indeed"),
        PerformanceScore=pick("Fully Meets", "Exceeds"),
        EngagementSurvey=r.uniform(1, 5, N).round(2),
        EmpSatisfaction=i(1, 6),
        SpecialProjectsCount=i(0, 8),
        DaysLateLast30=i(0, 6),
        Absences=i(1, 21),
    )
    F["marketing_kaggle"] = dict(
        Campaign_ID=np.arange(1, N + 1),
        Company=pick("A", "B", "C"),
        Campaign_Type=pick("Email", "Influencer", "Display"),
        Target_Audience=pick("Men", "Women", "All"),
        Duration=pick("15 days", "30 days"),
        Channel_Used=pick("Google Ads", "YouTube", "Instagram"),
        Conversion_Rate=r.uniform(0.01, 0.15, N).round(2),
        Acquisition_Cost=g(12500),
        ROI=r.uniform(2, 8, N).round(2),
        Location=pick("NY", "LA"),
        Clicks=i(100, 1000),
        Impressions=i(1000, 10000),
        Engagement_Score=i(1, 11),
        Customer_Segment=pick("Health", "Tech"),
        Date=d(),
    )
    F["google_ads"] = {
        "Campaign": pick(*[f"Camp {x}" for x in range(12)]),
        "Ad group": pick("a", "b"),
        "Day": d(days=90),
        "Clicks": i(0, 300),
        "Impr.": i(300, 9000),
        "CTR": r.uniform(0, 5, N).round(2),
        "Avg. CPC": g(12),
        "Cost": g(1500),
        "Conversions": r.poisson(4, N),
        "Cost / conv.": g(400),
    }
    F["stocks"] = dict(
        Date=pd.date_range("2020-01-01", periods=N),
        Open=g(500, 90),
        High=g(510, 90),
        Low=g(490, 90),
        Close=g(500, 90),
        Volume=i(10000, 900000),
    )
    F["covid"] = dict(
        date=d(),
        state=pick("KL", "MH", "DL"),
        confirmed=i(0, 9000),
        recovered=i(0, 9000),
        deaths=i(0, 120),
    )
    F["inventory"] = dict(
        SKU=ids("SKU"),
        Product_Name=ids("P"),
        Category=pick("A", "B", "C"),
        Stock_On_Hand=i(0, 900),
        Reorder_Level=i(20, 200),
        Unit_Cost=g(200),
        Warehouse=pick("W1", "W2"),
        Last_Restocked=d(),
    )
    F["survey"] = dict(
        Timestamp=d(days=20),
        Age_Group=pick("18-25", "26-35", "36+"),
        Q1_Easy_to_use=i(1, 6),
        Q2_Recommend=i(1, 6),
        Q3_Value=i(1, 6),
        City=pick("Pune", "Delhi"),
        Comments=ids("c"),
    )
    F["gst_register"] = {
        "Invoice No": ids("INV/"),
        "Invoice Date": d(days=360),
        "GSTIN of Customer": ids("27AAAAA"),
        "Customer Name": pick(*[f"Cust {x}" for x in range(80)]),
        "HSN": pick("8471", "8517"),
        "Taxable Value": g(40000, 1),
        "CGST": g(3600, 1),
        "SGST": g(3600, 1),
        "IGST": 0,
        "Invoice Value": g(47200, 1),
    }
    F["tally_ledger"] = {
        "Date": d(days=360),
        "Particulars": pick("Rent", "Salary", "Travel", "Sales"),
        "Vch Type": pick("Payment", "Receipt", "Journal"),
        "Vch No.": np.arange(1, N + 1),
        "Debit": g(9000, 0.6),
        "Credit": g(9000, 0.6),
    }
    F["crm"] = {
        "Opportunity Name": ids("Opp "),
        "Stage": pick("Prospecting", "Qualification", "Proposal", "Closed Won", "Closed Lost"),
        "Amount": g(50000, 1),
        "Close Date": d(),
        "Created Date": d("2022-06-01", 300),
        "Owner": pick("Asha", "Ben", "Chen", "Dev"),
        "Probability (%)": pick(10, 30, 60, 90),
        "Lead Source": pick("Web", "Partner"),
    }
    F["hotel"] = dict(
        hotel=pick("City", "Resort"),
        is_canceled=r.binomial(1, 0.37, N),
        lead_time=i(0, 400),
        arrival_date_year=i(2015, 2018),
        arrival_date_month=pick("January", "May", "July", "October"),
        stays_in_week_nights=i(0, 6),
        adults=i(1, 4),
        meal=pick("BB", "HB"),
        country=pick("PRT", "GBR"),
        market_segment=pick("Online TA", "Direct"),
        distribution_channel=pick("TA/TO", "Direct"),
        customer_type=pick("Transient", "Contract"),
        adr=g(101),
    )
    F["bank_churn"] = dict(
        RowNumber=np.arange(1, N + 1),
        CustomerId=np.arange(15600000, 15600000 + N),
        Surname=ids("S"),
        CreditScore=i(350, 850),
        Geography=pick("France", "Spain", "Germany"),
        Gender=pick("Male", "Female"),
        Age=i(18, 92),
        Tenure=i(0, 11),
        Balance=g(76000, 1),
        NumOfProducts=i(1, 5),
        HasCrCard=r.binomial(1, 0.7, N),
        IsActiveMember=r.binomial(1, 0.5, N),
        EstimatedSalary=g(100000),
        Exited=r.binomial(1, 0.2, N),
    )
    F["uber"] = dict(
        request_id=ids("R"),
        pickup_point=pick("Airport", "City"),
        driver_id=i(1, 300),
        status=pick("Trip Completed", "Cancelled", "No Cars Available"),
        request_timestamp=d(days=5),
        fare=g(300),
        distance_km=g(9),
        rating=i(1, 6),
    )
    F["school_fees"] = {
        "Admission No": ids("A"),
        "Class": pick("1", "2", "3", "4", "5"),
        "Section": pick("A", "B"),
        "Fee Amount": pick(12000, 15000, 18000),
        "Paid Amount": pick(0, 6000, 12000, 15000),
        "Due Date": d(days=200),
        "Payment Mode": pick("Cash", "Online"),
    }
    F["real_sales_team"] = {
        "Month": pick("Jan", "Feb", "Mar", "Apr", "May", "Jun"),
        "Salesperson": pick("Asha", "Ben", "Chen", "Dev", "Eli"),
        "Region": pick("North", "South"),
        "Sales Target": g(90000, 40),
        "Actual Sales": g(88000, 20),
        "Commission": g(4000, 20),
    }
    F["clinic_visits"] = dict(
        visit_date=d(),
        patient_age=i(1, 90),
        department=pick("ENT", "Ortho"),
        consultation_fee=pick(500, 700, 900),
        waiting_minutes=g(25, 2),
        no_show=yes(0.12),
    )
    F["spotify"] = dict(
        track_name=ids("T"),
        artist=pick(*[f"A{x}" for x in range(200)]),
        streams=i(1000, 9000000),
        danceability=r.uniform(0, 1, N).round(3),
        energy=r.uniform(0, 1, N).round(3),
        tempo=r.normal(120, 25, N).round(1),
        popularity=i(0, 100),
    )
    F["expense_claims"] = {
        "Employee Name": pick(*[f"E{x}" for x in range(60)]),
        "Claim Date": d(days=300),
        "Expense Type": pick("Travel", "Meals", "Hotel"),
        "Claim Amount": g(3200, 1),
        "Approved Amount": g(3000, 1),
        "Status": pick("Approved", "Rejected", "Pending"),
    }
    return F


def sample_files():
    """{name: DataFrame}, the same on every call."""
    return {k: pd.DataFrame(v) for k, v in {**_public_data_sets(), **_everyday_exports()}.items()}
