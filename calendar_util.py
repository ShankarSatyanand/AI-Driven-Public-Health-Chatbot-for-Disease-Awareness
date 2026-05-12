import os
import re
import uuid
from datetime import datetime
from dateutil.relativedelta import relativedelta
from ics import Calendar, Event

CALENDAR_DIR = "static/calendars"

def create_ics_file(vaccine_data_dict: dict, dob_str: str, lang: str) -> str:
    try:
        dob = datetime.strptime(dob_str, "%d-%m-%Y")
        calendar = Calendar()
        
        pick = lambda item: item.get(lang, item.get("en", "")) if isinstance(item, dict) else item

        for vaccine_name, vaccine_data in vaccine_data_dict.items():
            # Compute offset
            weeks = vaccine_data.get("offset", {}).get("weeks", {}).get(lang, 0)
            months = vaccine_data.get("offset", {}).get("months", {}).get(lang, 0)
            years = vaccine_data.get("offset", {}).get("years", {}).get(lang, 0)
            
            event_date = dob + relativedelta(weeks=weeks, months=months, years=years)
            
            # Create event
            e = Event()
            e.name = f"Vaccine Reminder: {pick(vaccine_data['disease'])}"
            e.begin = event_date
            e.description = f"Reminder for {pick(vaccine_data['disease'])} vaccine due at {pick(vaccine_data['age_group'])}. Please consult your doctor."
            e.make_all_day()
            calendar.events.add(e)

        # Save calendar
        if not os.path.exists(CALENDAR_DIR):
            os.makedirs(CALENDAR_DIR)
            
        filename = f"{uuid.uuid4()}.ics"
        filepath = os.path.join(CALENDAR_DIR, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.writelines(calendar.serialize())
            
        return f"/static/calendars/{filename}"

    except Exception as e:
        print(f"Error creating ICS file: {e}")
        return None
