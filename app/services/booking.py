import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from config import settings
from app.core.database import BookingDB

_db = BookingDB()


def process_booking(full_name: str, email: str, date: str, time: str) -> dict:
    if not full_name.strip():
        raise ValueError("full_name cannot be empty.")
    if "@" not in email:
        raise ValueError("Invalid email address.")

    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise ValueError("date must be in YYYY-MM-DD format.")

    try:
        datetime.strptime(time, "%H:%M")
    except ValueError:
        raise ValueError("time must be in HH:MM (24-hour) format.")

    booking_id = _db.save_booking(full_name, email, date, time)

    try:
        _send_confirmation_email(full_name, email, date, time)
    except Exception as exc:
        print(f"[Warning] Confirmation email failed: {exc}")

    return {
        "booking_id": booking_id,
        "message": f"Booking confirmed for {full_name} on {date} at {time}.",
    }


def _send_confirmation_email(full_name: str, email: str, date: str, time: str):
    subject = f"Interview Booking Confirmed — {date} at {time}"
    body = (
        f"Hi {full_name},\n\n"
        f"Your interview has been booked successfully.\n\n"
        f"  Name  : {full_name}\n"
        f"  Email : {email}\n"
        f"  Date  : {date}\n"
        f"  Time  : {time}\n\n"
        f"Please be available at the scheduled time.\n\n"
        f"Regards,\nRAG Agent System"
    )

    msg = MIMEMultipart()
    msg["From"] = settings.smtp_user
    msg["To"] = settings.confirmation_email_to
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as server:
        server.starttls()
        server.login(settings.smtp_user, settings.smtp_password)
        server.sendmail(settings.smtp_user, settings.confirmation_email_to, msg.as_string())
