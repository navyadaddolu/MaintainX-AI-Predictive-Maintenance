import numpy as np
import joblib
import smtplib
from datetime import datetime

from flask import Flask,render_template,request,redirect,session,jsonify,flash
from flask_mysqldb import MySQL
from tensorflow.keras.models import load_model
from apscheduler.schedulers.background import BackgroundScheduler

app = Flask(__name__)
app.secret_key="maintainx_secret"

# -------------------------
# DATABASE CONFIG
# -------------------------

app.config["MYSQL_HOST"]="localhost"
app.config["MYSQL_USER"]="root"
app.config["MYSQL_PASSWORD"]="navya@123456789"
app.config["MYSQL_DB"]="maintainx_ai"

mysql = MySQL(app)

def get_cursor():
    return mysql.connection.cursor()

# -------------------------
# LOAD MODELS
# -------------------------

try:
    xgb_model = joblib.load("models/xgboost_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    lstm_model = load_model("models/lstm_model.h5")
    print("Models loaded successfully")
except Exception as e:
    print("Model loading error:",e)

# -------------------------
# AUTH HELPERS
# -------------------------

def login_required():
    if "user_id" not in session:
        return redirect("/")

def admin_required():
    if "user_id" not in session:
        return redirect("/")
    if session.get("role")!="admin":
        return redirect("/dashboard")

# -------------------------
# RISK + RECOMMENDATION
# -------------------------

def risk_info(prob):

    if prob < 0.05:
        return "Low Risk","Machine operating normally"

    elif prob < 0.15:
        return "Medium Risk","Inspect vibration and cooling system"

    else:
        return "High Risk","Service required within 5 days"

# -------------------------
# EMAIL ALERT
# -------------------------

def send_alert(machine,risk):

    if risk!="High Risk":
        return

    try:

        sender="maintainxai@gmail.com"
        password="your_app_password"

        msg=f"Subject:MaintainX Alert\n\nCritical Alert: Machine {machine} High Failure Risk"

        server=smtplib.SMTP("smtp.gmail.com",587)
        server.starttls()
        server.login(sender,password)
        server.sendmail(sender,sender,msg)
        server.quit()

    except:
        print("Email sending failed")

# -------------------------
# FEATURE ENGINEERING
# -------------------------

def get_extra_features(machineID):

    cur=get_cursor()

    # error count
    cur.execute("SELECT COUNT(*) FROM errors WHERE machineID=%s",(machineID,))
    error_count=cur.fetchone()[0]

    # maintenance count
    cur.execute("SELECT COUNT(*) FROM maint WHERE machineID=%s",(machineID,))
    maint_count=cur.fetchone()[0]

    # time since last maintenance
    cur.execute("""
    SELECT datetime FROM maint
    WHERE machineID=%s
    ORDER BY datetime DESC
    LIMIT 1
    """,(machineID,))

    row=cur.fetchone()

    if row:
        last=row[0]
        time_since=(datetime.now()-last).days
    else:
        time_since=0

    # machine age
    cur.execute("SELECT age FROM machines WHERE machineID=%s",(machineID,))
    age=cur.fetchone()[0]

    return error_count,maint_count,time_since,age

# -------------------------
# PREDICTION LOGIC
# -------------------------

def predict_machine(machineID,data):

    error_count,maint_count,time_since,age = get_extra_features(machineID)

    # append extra features
    extra=np.array([[age,error_count,maint_count,time_since]])

    latest=data[-1]
    latest=np.concatenate([latest,extra[0]])

    latest=latest.reshape(1,-1)
    latest=scaler.transform(latest)

    current_prob=xgb_model.predict_proba(latest)[0][1]

    health=(1-current_prob)*100

    

    # prepare sequence for LSTM
    seq=[]

    for row in data:
        r=np.concatenate([row,[age,error_count,maint_count,time_since]])
        seq.append(r)

    seq=np.array(seq)

    seq=scaler.transform(seq)

    seq=seq.reshape(1,30,8)

    future_prob=lstm_model.predict(seq)[0][0]
    final_prob=max(current_prob,future_prob)
    risk,rec=risk_info(final_prob)
    return health,risk,rec,current_prob,future_prob

# -------------------------
# AUTO MONITORING
# -------------------------

def auto_monitor():

    cur=get_cursor()

    cur.execute("SELECT machineID FROM machines")
    machines=cur.fetchall()

    for m in machines:

        machineID=m[0]

        cur.execute("""
        SELECT volt,rotate,pressure,vibration
        FROM telemetry
        WHERE machineID=%s
        ORDER BY datetime DESC
        LIMIT 30
        """,(machineID,))

        rows=cur.fetchall()

        if len(rows)<30:
            continue

        data=np.array(rows)

        health,risk,rec,prob,_ = predict_machine(machineID,data)

        cur.execute("""
        INSERT INTO prediction_history
        (user_id,machineID,health_score,risk_level,failure_probability)
        VALUES(%s,%s,%s,%s,%s)
        """,(1,machineID,health,risk,prob))

        mysql.connection.commit()

        send_alert(machineID,risk)

    print("Auto Monitoring Executed")

# -------------------------
# HOME
# -------------------------

@app.route("/")
def home():
    return render_template("login.html")

# -------------------------
# REGISTER
# -------------------------

@app.route("/register",methods=["POST"])
def register():

    name=request.form["name"]
    email=request.form["email"]
    password=request.form["password"]

    cur=get_cursor()

    cur.execute("""
    INSERT INTO users(name,email,password,role,status)
    VALUES(%s,%s,%s,'user','active')
    """,(name,email,password))

    mysql.connection.commit()

    return redirect("/")

# -------------------------
# LOGIN
# -------------------------

@app.route("/login",methods=["POST"])
def login():

    email=request.form["email"]
    password=request.form["password"]

    cur=get_cursor()

    cur.execute("""
    SELECT * FROM users
    WHERE email=%s AND password=%s AND status='active'
    """,(email,password))

    user=cur.fetchone()

    if user:

        session["user_id"]=user[0]
        session["role"]=user[4]

        if user[4]=="admin":
            return redirect("/admin_dashboard")

        return redirect("/dashboard")

    return "Login Failed"

# -------------------------
# USER DASHBOARD
# -------------------------

@app.route("/dashboard")
def dashboard():

    res=login_required()
    if res: return res

    cur=get_cursor()

    cur.execute("SELECT machineID FROM machines")
    machines=cur.fetchall()

    return render_template("dashboard.html",machines=machines)


# -------------------------
# PREDICTION
# -------------------------

@app.route("/predict",methods=["POST"])
def predict():

    res=login_required()
    if res: return res

    machineID=request.form["machineID"]

    cur=get_cursor()

    cur.execute("""
    SELECT volt,rotate,pressure,vibration
    FROM telemetry
    WHERE machineID=%s
    ORDER BY datetime DESC
    LIMIT 30
    """,(machineID,))

    rows=cur.fetchall()

    if len(rows)<30:
        return "Not enough telemetry data"

    data=np.array(rows)

    try:

        health,risk,rec,current_prob,future_prob = predict_machine(machineID,data)

    except Exception as e:
        return f"Prediction failed: {e}"

    cur.execute("""
    INSERT INTO prediction_history
    (user_id,machineID,health_score,risk_level,failure_probability)
    VALUES(%s,%s,%s,%s,%s)
    """,(session["user_id"],machineID,health,risk,current_prob))

    mysql.connection.commit()

    send_alert(machineID,risk)

    return render_template(
        "result.html",
        health=round(health,2),
        risk=risk,
        current_prob=round(current_prob,3),
        recommendation=rec,
        future_prob=round(future_prob,3),
        machineID=machineID
    )
# -------------------------
# TREND GRAPH
# -------------------------

@app.route("/trend/<machineID>")
def trend(machineID):

    res=login_required()
    if res: return res

    cur=get_cursor()

    cur.execute("""
    SELECT health_score,failure_probability,prediction_time
    FROM prediction_history
    WHERE machineID=%s
    """,(machineID,))

    data=cur.fetchall()

    return jsonify(data)

# -------------------------
# HISTORY
# -------------------------

@app.route("/history")
def history():

    res=login_required()
    if res: return res

    cur=get_cursor()

    cur.execute("""
    SELECT machineID,health_score,risk_level,failure_probability,prediction_time
    FROM prediction_history
    ORDER BY prediction_time DESC
    """)

    data=cur.fetchall()

    return render_template("history.html",data=data)

# -------------------------
# ADMIN DASHBOARD
# -------------------------

@app.route("/admin_dashboard")
def admin_dashboard():
    res=login_required()
    if res:return res
    res=admin_required()
    if res: return res

    cur=get_cursor()

    cur.execute("SELECT COUNT(*) FROM machines")
    machines=cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM users")
    users=cur.fetchone()[0]

    cur.execute("SELECT COUNT(*) FROM prediction_history")
    predictions=cur.fetchone()[0]

    return render_template(
        "admin_dashboard.html",
        machines=machines,
        users=users,
        predictions=predictions
    )

# -------------------------
# USER MANAGEMENT
# -------------------------

@app.route("/admin/users")
def admin_users():

    res=admin_required()
    if res: return res

    cur=get_cursor()
    cur.execute("SELECT * FROM users")
    users=cur.fetchall()

    return render_template("users.html",users=users)

@app.route("/admin/delete_user/<id>")
def delete_user(id):

    res=admin_required()
    if res: return res

    cur=get_cursor()
    cur.execute("DELETE FROM users WHERE id=%s",(id,))
    mysql.connection.commit()

    return redirect("/admin/users")

# -------------------------
# MACHINE MANAGEMENT
# -------------------------

@app.route("/admin/machines")
def admin_machines():

    res=admin_required()
    if res: return res

    cur=get_cursor()
    cur.execute("SELECT * FROM machines")
    machines=cur.fetchall()

    return render_template("machines.html",machines=machines)

@app.route("/admin/add_machine",methods=["POST"])
def add_machine():

    res=admin_required()
    if res: return res

    machineID=request.form["machineID"]
    model=request.form["model"]
    age=request.form["age"]

    cur=get_cursor()

    cur.execute("""
    INSERT INTO machines(machineID,model,age)
    VALUES(%s,%s,%s)
    """,(machineID,model,age))

    mysql.connection.commit()

    return redirect("/admin/machines")

@app.route("/admin/delete_machine/<id>")
def delete_machine(id):

    res=admin_required()
    if res: return res

    cur=get_cursor()

    cur.execute("DELETE FROM machines WHERE machineID=%s",(id,))
    mysql.connection.commit()

    return redirect("/admin/machines")

# -------------------------
# MAINTENANCE SCHEDULE
# -------------------------

@app.route("/admin/schedule",methods=["POST"])
def schedule():

    res=admin_required()
    if res: return res

    machineID=request.form["machineID"]
    date=request.form["date"]
    engineer=request.form["engineer"]

    cur=get_cursor()

    cur.execute("""
    INSERT INTO maintenance_schedule(machineID,date,engineer)
    VALUES(%s,%s,%s)
    """,(machineID,date,engineer))

    mysql.connection.commit()
    flash("Maintenace Scheduled Successfully!")
    return redirect("/admin/maintenance_schedule")
# -------------------------
# MAINTENANCE PAGE
# -------------------------

@app.route("/admin/maintenance_schedule")
def maintenance_page():

    res = admin_required()
    if res: return res

    cur = get_cursor()

    cur.execute("SELECT machineID FROM machines")
    machines = cur.fetchall()
    cur.execute(""" SELECT machineID,date,engineer FROM maintenance_schedule ORDER BY date DESC""")
    schedules=cur.fetchall()
    return render_template("maintenance_schedule.html", machines=machines,schedules=schedules)
# -------------------------
# LOGOUT
# -------------------------

@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")

# -------------------------
# AUTO MONITOR SCHEDULER
# -------------------------

scheduler = BackgroundScheduler()

scheduler.add_job(
    func=auto_monitor,
    trigger="interval",
    minutes=10
)

scheduler.start()

# -------------------------

if __name__=="__main__":
    app.run(debug=True)