from flask import Flask, render_template, request, jsonify
import json
import os
import string
import unicodedata
import random
from datetime import datetime
import nltk
from nltk.stem import WordNetLemmatizer
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from collections import defaultdict, deque
import pickle

app = Flask(__name__, template_folder='templates2', static_folder='static2')

# Agregar variables de autenticación
admin_credentials = {
    "admin": "aulasteam2025T"
}
is_admin_mode = False

# Descargar recursos necesarios de NLTK
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

# Definición de stop words
stop_words = {
    'que', 'cual', 'quien', 'quienes', 'cuales', 'como', 'donde', 'cuando', 'cuanto', 'cuantos', 'por', 'para',
    'con', 'sin', 'sobre', 'tras', 'entre', 'hasta', 'desde', 'durante', 'mediante', 'según', 'ante', 'bajo',
    'los', 'las', 'el', 'la', 'lo', 'un', 'una', 'unos', 'unas',
    'y', 'o', 'pero', 'aunque', 'si', 'no', 'ni', 'mas', 'sino', 'porque',
    'en', 'de', 'a', 'al', 'del',
    'es', 'son', 'fue', 'fueron', 'ser', 'era', 'eran', 'ha', 'han', 'he', 'has', 'hay', 'había', 'habían', 'está', 'están', 'estaba', 'estaban', 'estuvo', 'estuvieron',
    'tiene', 'tienen', 'tuvo', 'tenía', 'tenían', 'tener',
    'yo', 'tú', 'él', 'ella', 'usted', 'nosotros', 'nosotras', 'vosotros', 'vosotras', 'ellos', 'ellas', 'ustedes',
    'me', 'te', 'se', 'nos', 'os', 'mi', 'mis', 'tu', 'tus', 'su', 'sus', 'nuestro', 'nuestra', 'nuestros', 'nuestras',
    'le', 'les', 'lo', 'la', 'los', 'las',
    'algo', 'alguien', 'nadie', 'nada', 'todo', 'todos', 'todas', 'ninguno', 'ninguna', 'cualquier', 'cualquiera',
    'este', 'esta', 'estos', 'estas', 'eso', 'esa', 'ese', 'aquello', 'aquel', 'aquella', 'aquellos', 'aquellas',
    'ya', 'aún', 'todavía', 'también', 'tampoco', 'pues', 'entonces', 'luego', 'además',
    'así', 'cierto', 'claro', 'bien', 'mal', 'mucho', 'poco', 'más', 'menos',
    'cada', 'otro', 'otros', 'otra', 'otras'
}


# Palabras importantes con pesos
palabras_importantes = {
    'steam': 2.0,
    'educación': 1.5,
    'aprendizaje': 1.5,
    'tecnología': 1.3,
    'ciencia': 1.3,
    'matemáticas': 1.3,
    'arte': 1.3,
    'ingeniería': 1.3,
    'taller': 1.2,
    'curso': 1.2,
    'clase': 1.2,
    'proyecto': 1.2,
    'estudiante': 1.2,
    'profesor': 1.2,
    'escuela': 1.2
}

# Agregar estas constantes al inicio del archivo, después de los imports
RESPUESTAS_CORTAS = {
    'no': [
        "Entiendo, ¿hay algo más en lo que pueda ayudarte?",
        "De acuerdo, ¿te gustaría hablar de otro tema?",
        "Perfecto, ¿en qué más puedo ayudarte?"
    ],
    'ok': [
        "¡Genial! ¿Hay algo más que quieras saber?",
        "Perfecto, ¿puedo ayudarte con algo más?",
        "¡Excelente! ¿Qué más te gustaría conocer?"
    ],
    'gracias': [
        "¡De nada! 😊 ¿En qué más puedo ayudarte?",
        "¡Es un placer ayudarte! 😊",
        "¡Con gusto! 😊 ¿Necesitas algo más?"
    ],
    'hola': [
        "¡Hola! 😊 ¿En qué puedo ayudarte hoy?",
        "¡Hola! 😊 ¿Qué te gustaría saber sobre el aula STEAM?",
        "¡Hola! 😊 Estoy aquí para ayudarte"
        
    ]
}

RESPUESTAS_CURIOSAS = [
    "¡Qué interesante! 🤔 Aunque no estoy seguro de cómo relacionarlo con el aula STEAM...",
    "Mmm... no esperaba esa palabra. ¿Te gustaría hablar sobre el aula STEAM?",
    "¡Vaya! 😊 Eso me hace pensar... ¿te gustaría conocer más sobre nuestras actividades?",
    "¡Curioso! 🤔 ¿Sabías que en el aula STEAM tenemos muchas cosas interesantes que mostrar?",
    "¡Interesante elección! 😊 ¿Te gustaría saber más sobre lo que hacemos en el aula STEAM?"
]

RESPUESTAS_NO_ENTENDIDO = [
    "Mmm... eso no lo sé, pero me encantaría aprenderlo contigo 😊",
    "No estoy seguro, ¿puedes decirme más? 🤔",
    "¡Buena pregunta! Aún no tengo una respuesta para eso. ¿Te gustaría saber sobre otro tema?",
    "Interesante... ¿podrías explicarme más sobre lo que buscas? 🤔",
    "Vaya, no estoy seguro de entender. ¿Te gustaría hablar sobre el aula STEAM? 😊",
    "Mmm... ¿podrías reformularlo de otra manera? 🤔",
    "¡Qué curioso! ¿Te gustaría contarme más sobre lo que buscas? 😊",
    "No se brother, que quieres que te diga 🤔😎😯🥱",
    "No entiendo, que quieres que te diga 🤔😎😯🥱",
]

class EventManager:
    def __init__(self):
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.events_file = os.path.join(self.current_dir, "eventos_steam.json")
        
        if not os.path.exists(self.events_file):
            with open(self.events_file, 'w', encoding='utf-8') as file:
                json.dump({"eventos": []}, file, ensure_ascii=False, indent=4)
        
        self.events = self.load_events()

    def load_events(self):
        try:
            with open(self.events_file, 'r', encoding='utf-8') as file:
                data = json.load(file)
                if not isinstance(data, dict):
                    data = {"eventos": []}
                elif "eventos" not in data:
                    data["eventos"] = []
                return data["eventos"]
        except Exception as e:
            print(f"Error cargando eventos: {e}")
            return []

    def save_events(self, events):
        try:
            with open(self.events_file, 'w', encoding='utf-8') as file:
                json.dump({"eventos": events}, file, ensure_ascii=False, indent=4)
            return True
        except Exception as e:
            print(f"Error guardando eventos: {e}")
            return False

    def add_event(self, nombre, fecha, hora, lugar, descripcion):
        try:
            fecha_hora = datetime.strptime(f"{fecha} {hora}", "%Y-%m-%d %H:%M")
            
            if fecha_hora <= datetime.now():
                return False, "La fecha del evento debe ser futura"

            # Verificar si ya existe un evento similar
            for evento in self.events:
                if (evento['nombre'] == nombre and 
                    evento['fecha'] == fecha_hora.strftime("%Y-%m-%d %H:%M")):
                    return False, "Este evento ya existe"

            nuevo_evento = {
                "nombre": nombre,
                "fecha": fecha_hora.strftime("%Y-%m-%d %H:%M"),
                "lugar": lugar,
                "descripcion": descripcion,
                "estado": "Programado",
                "asistentes": [],
                "documentos": [],
                "fecha_creacion": datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            
            self.events.append(nuevo_evento)
            self.save_events(self.events)
            return True, "Evento agregado correctamente"
        except ValueError:
            return False, "Formato de fecha u hora incorrecto"

    def edit_event(self, nombre_actual, nuevo_nombre=None, nueva_fecha=None, nueva_hora=None, nuevo_lugar=None, nueva_descripcion=None):
        try:
            evento = self.get_event_by_name(nombre_actual)
            if not evento:
                return False, "Evento no encontrado"

            if nuevo_nombre:
                # Verificar si el nuevo nombre ya existe
                if nuevo_nombre.lower() != nombre_actual.lower():
                    if self.get_event_by_name(nuevo_nombre):
                        return False, "Ya existe un evento con ese nombre"
                evento['nombre'] = nuevo_nombre

            if nueva_fecha and nueva_hora:
                try:
                    nueva_fecha_hora = datetime.strptime(f"{nueva_fecha} {nueva_hora}", "%Y-%m-%d %H:%M")
                    if nueva_fecha_hora <= datetime.now():
                        return False, "La fecha del evento debe ser futura"
                    evento['fecha'] = nueva_fecha_hora.strftime("%Y-%m-%d %H:%M")
                except ValueError:
                    return False, "Formato de fecha u hora incorrecto"

            if nuevo_lugar:
                evento['lugar'] = nuevo_lugar
            if nueva_descripcion:
                evento['descripcion'] = nueva_descripcion

            self.save_events(self.events)
            return True, "Evento actualizado correctamente"
        except Exception as e:
            return False, f"Error al editar evento: {str(e)}"

    def delete_event(self, nombre):
        try:
            evento = self.get_event_by_name(nombre)
            if not evento:
                return False, "Evento no encontrado"

            self.events = [e for e in self.events if e['nombre'].lower() != nombre.lower()]
            self.save_events(self.events)
            return True, "Evento eliminado correctamente"
        except Exception as e:
            return False, f"Error al eliminar evento: {str(e)}"

    def get_event_by_name(self, nombre):
        for evento in self.events:
            if evento['nombre'].lower() == nombre.lower():
                return evento
        return None

    def get_upcoming_events(self):
        current_events = []
        for event in self.events:
            try:
                event_date = datetime.strptime(event['fecha'], "%Y-%m-%d %H:%M")
                if event_date > datetime.now():
                    current_events.append(event)
            except Exception as e:
                print(f"Error procesando evento: {e}")
        
        return sorted(current_events, key=lambda x: datetime.strptime(x['fecha'], "%Y-%m-%d %H:%M"))

    def get_past_events(self):
        past_events = []
        for event in self.events:
            try:
                event_date = datetime.strptime(event['fecha'], "%Y-%m-%d %H:%M")
                if event_date <= datetime.now():
                    past_events.append(event)
            except Exception as e:
                print(f"Error procesando evento: {e}")
        
        return sorted(past_events, key=lambda x: datetime.strptime(x['fecha'], "%Y-%m-%d %H:%M"), reverse=True)

    def get_events_by_date(self, fecha):
        try:
            fecha_busqueda = datetime.strptime(fecha, "%Y-%m-%d")
            eventos_fecha = []
            for evento in self.events:
                event_date = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                if event_date.date() == fecha_busqueda.date():
                    eventos_fecha.append(evento)
            return eventos_fecha
        except ValueError:
            return []

    def get_events_by_month(self, mes, año):
        try:
            eventos_mes = []
            for evento in self.events:
                event_date = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                if event_date.month == mes and event_date.year == año:
                    eventos_mes.append(evento)
            return sorted(eventos_mes, key=lambda x: datetime.strptime(x['fecha'], "%Y-%m-%d %H:%M"))
        except Exception as e:
            print(f"Error obteniendo eventos por mes: {e}")
            return []

    def add_attendee(self, nombre_evento, nombre_asistente):
        try:
            evento = self.get_event_by_name(nombre_evento)
            if not evento:
                return False, "Evento no encontrado"

            if nombre_asistente.lower() not in [a.lower() for a in evento['asistentes']]:
                evento['asistentes'].append(nombre_asistente)
                self.save_events(self.events)
                return True, "Asistente agregado correctamente"
            return False, "El asistente ya está registrado"
        except Exception as e:
            return False, f"Error al agregar asistente: {str(e)}"

    def remove_attendee(self, nombre_evento, nombre_asistente):
        try:
            evento = self.get_event_by_name(nombre_evento)
            if not evento:
                return False, "Evento no encontrado"

            evento['asistentes'] = [a for a in evento['asistentes'] if a.lower() != nombre_asistente.lower()]
            self.save_events(self.events)
            return True, "Asistente removido correctamente"
        except Exception as e:
            return False, f"Error al remover asistente: {str(e)}"

    def add_document_to_event(self, nombre_evento, nombre_documento, url_documento):
        try:
            evento = self.get_event_by_name(nombre_evento)
            if not evento:
                return False, "Evento no encontrado"

            nuevo_documento = {
                "nombre": nombre_documento,
                "url": url_documento,
                "fecha_agregado": datetime.now().strftime("%Y-%m-%d %H:%M")
            }
            evento['documentos'].append(nuevo_documento)
            self.save_events(self.events)
            return True, "Documento agregado al evento correctamente"
        except Exception as e:
            return False, f"Error al agregar documento al evento: {str(e)}"

    def get_event_statistics(self):
        try:
            total_eventos = len(self.events)
            eventos_por_estado = {}
            eventos_por_mes = {}
            
            for evento in self.events:
                # Estadísticas por estado
                estado = evento['estado']
                eventos_por_estado[estado] = eventos_por_estado.get(estado, 0) + 1
                
                # Estadísticas por mes
                fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                mes_año = f"{fecha.year}-{fecha.month:02d}"
                eventos_por_mes[mes_año] = eventos_por_mes.get(mes_año, 0) + 1

            return {
                "total_eventos": total_eventos,
                "eventos_por_estado": eventos_por_estado,
                "eventos_por_mes": eventos_por_mes
            }
        except Exception as e:
            print(f"Error obteniendo estadísticas: {e}")
            return None

class ProjectManager:
    def __init__(self):
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.projects_file = os.path.join(self.current_dir, "proyectos_steam.json")
        
        if not os.path.exists(self.projects_file):
            with open(self.projects_file, 'w', encoding='utf-8') as file:
                json.dump({"proyectos": []}, file, ensure_ascii=False, indent=4)
        
        self.projects = self.load_projects()

    def load_projects(self):
        try:
            with open(self.projects_file, 'r', encoding='utf-8') as file:
                data = json.load(file)
                if not isinstance(data, dict):
                    data = {"proyectos": []}
                elif "proyectos" not in data:
                    data["proyectos"] = []
                return data["proyectos"]
        except Exception as e:
            print(f"Error cargando proyectos: {e}")
            return []

    def save_projects(self, projects):
        try:
            with open(self.projects_file, 'w', encoding='utf-8') as file:
                json.dump({"proyectos": projects}, file, ensure_ascii=False, indent=4)
            return True
        except Exception as e:
            print(f"Error guardando proyectos: {e}")
            return False

    def add_project(self, nombre, descripcion, encargado, estado="En desarrollo"):
        try:
            # Verificar si ya existe un proyecto similar
            for proyecto in self.projects:
                if proyecto['nombre'].lower() == nombre.lower():
                    return False, "Este proyecto ya existe"

            nuevo_proyecto = {
                "nombre": nombre,
                "descripcion": descripcion,
                "encargado": encargado,
                "estado": estado,
                "fecha_inicio": datetime.now().strftime("%Y-%m-%d"),
                "miembros": [],
                "documentos": [],
                "fecha_actualizacion": datetime.now().strftime("%Y-%m-%d")
            }
            
            self.projects.append(nuevo_proyecto)
            self.save_projects(self.projects)
            
            # Actualizar el intent de investigación
            self.update_investigacion_intent()
            
            return True, "Proyecto agregado correctamente"
        except Exception as e:
            return False, f"Error al agregar proyecto: {str(e)}"

    def edit_project(self, nombre_actual, nuevo_nombre=None, nueva_descripcion=None, nuevo_encargado=None, nuevo_estado=None):
        try:
            proyecto = self.get_project_by_name(nombre_actual)
            if not proyecto:
                return False, "Proyecto no encontrado"

            if nuevo_nombre:
                # Verificar si el nuevo nombre ya existe
                if nuevo_nombre.lower() != nombre_actual.lower():
                    if self.get_project_by_name(nuevo_nombre):
                        return False, "Ya existe un proyecto con ese nombre"
                proyecto['nombre'] = nuevo_nombre

            if nueva_descripcion:
                proyecto['descripcion'] = nueva_descripcion
            if nuevo_encargado:
                proyecto['encargado'] = nuevo_encargado
            if nuevo_estado:
                proyecto['estado'] = nuevo_estado

            proyecto['fecha_actualizacion'] = datetime.now().strftime("%Y-%m-%d")
            self.save_projects(self.projects)
            self.update_investigacion_intent()
            return True, "Proyecto actualizado correctamente"
        except Exception as e:
            return False, f"Error al editar proyecto: {str(e)}"

    def delete_project(self, nombre):
        try:
            proyecto = self.get_project_by_name(nombre)
            if not proyecto:
                return False, "Proyecto no encontrado"

            self.projects = [p for p in self.projects if p['nombre'].lower() != nombre.lower()]
            self.save_projects(self.projects)
            self.update_investigacion_intent()
            return True, "Proyecto eliminado correctamente"
        except Exception as e:
            return False, f"Error al eliminar proyecto: {str(e)}"

    def get_project_by_name(self, nombre):
        for proyecto in self.projects:
            if proyecto['nombre'].lower() == nombre.lower():
                return proyecto
        return None

    def get_projects_by_state(self, estado):
        return [p for p in self.projects if p['estado'].lower() == estado.lower()]

    def get_projects_by_member(self, nombre_miembro):
        return [p for p in self.projects if nombre_miembro.lower() in [m.lower() for m in p['miembros']]]

    def add_member_to_project(self, nombre_proyecto, nombre_miembro):
        try:
            proyecto = self.get_project_by_name(nombre_proyecto)
            if not proyecto:
                return False, "Proyecto no encontrado"

            if nombre_miembro.lower() not in [m.lower() for m in proyecto['miembros']]:
                proyecto['miembros'].append(nombre_miembro)
                proyecto['fecha_actualizacion'] = datetime.now().strftime("%Y-%m-%d")
                self.save_projects(self.projects)
                return True, "Miembro agregado al proyecto correctamente"
            return False, "El miembro ya está en el proyecto"
        except Exception as e:
            return False, f"Error al agregar miembro al proyecto: {str(e)}"

    def remove_member_from_project(self, nombre_proyecto, nombre_miembro):
        try:
            proyecto = self.get_project_by_name(nombre_proyecto)
            if not proyecto:
                return False, "Proyecto no encontrado"

            proyecto['miembros'] = [m for m in proyecto['miembros'] if m.lower() != nombre_miembro.lower()]
            proyecto['fecha_actualizacion'] = datetime.now().strftime("%Y-%m-%d")
            self.save_projects(self.projects)
            return True, "Miembro removido del proyecto correctamente"
        except Exception as e:
            return False, f"Error al remover miembro del proyecto: {str(e)}"

    def add_document_to_project(self, nombre_proyecto, nombre_documento, url_documento):
        try:
            proyecto = self.get_project_by_name(nombre_proyecto)
            if not proyecto:
                return False, "Proyecto no encontrado"

            nuevo_documento = {
                "nombre": nombre_documento,
                "url": url_documento,
                "fecha_agregado": datetime.now().strftime("%Y-%m-%d")
            }
            proyecto['documentos'].append(nuevo_documento)
            proyecto['fecha_actualizacion'] = datetime.now().strftime("%Y-%m-%d")
            self.save_projects(self.projects)
            return True, "Documento agregado al proyecto correctamente"
        except Exception as e:
            return False, f"Error al agregar documento al proyecto: {str(e)}"

    def get_project_statistics(self):
        try:
            total_proyectos = len(self.projects)
            proyectos_por_estado = {}
            for proyecto in self.projects:
                estado = proyecto['estado']
                proyectos_por_estado[estado] = proyectos_por_estado.get(estado, 0) + 1

            return {
                "total_proyectos": total_proyectos,
                "proyectos_por_estado": proyectos_por_estado
            }
        except Exception as e:
            print(f"Error obteniendo estadísticas: {e}")
            return None

    def update_investigacion_intent(self):
        try:
            # Cargar los intents actuales
            intents = load_intents()
            
            # Encontrar el intent de investigación
            investigacion_intent = None
            for intent in intents['intents']:
                if intent.get('intent') == 'investigacion_steam':
                    investigacion_intent = intent
                    break
            
            if not investigacion_intent:
                # Si no existe, crear uno nuevo
                investigacion_intent = {
                    "intent": "investigacion_steam",
                    "patterns": [
                        "qué investigaciones hay",
                        "qué proyectos de investigación hay",
                        "qué estudios se hacen",
                        "qué investigan",
                        "qué analizan",
                        "qué estudian",
                        "qué desarrollan",
                        "qué investigaciones se realizan",
                        "qué proyectos de investigación se desarrollan",
                        "qué investigaciones se llevan a cabo",
                        "muéstrame los proyectos",
                        "dime qué proyectos hay",
                        "cuáles son los proyectos",
                        "qué proyectos están activos",
                        "qué proyectos están en desarrollo",
                        "qué proyectos están completados",
                        "qué proyectos están en pausa"
                    ],
                    "responses": []
                }
                intents['intents'].append(investigacion_intent)
            
            # Crear la respuesta con los proyectos actuales
            if self.projects:
                response = "📋 PROYECTOS DE INVESTIGACIÓN\n"
                response += "════════════════════════════════════════\n\n"
                
                for proyecto in self.projects:
                    response += f"📌 {proyecto['nombre']}\n"
                    response += f"👤 Encargado: {proyecto['encargado']}\n"
                    response += f"📝 Descripción: {proyecto['descripcion']}\n"
                    response += f"📅 Inicio: {proyecto['fecha_inicio']}\n"
                    response += f"📊 Estado: {proyecto['estado']}\n"
                    if proyecto['miembros']:
                        response += f"👥 Miembros: {', '.join(proyecto['miembros'])}\n"
                    response += "─────────────────────\n"
            else:
                response = "Actualmente no hay proyectos de investigación activos en el aula STEAM."
            
            # Actualizar la respuesta en el intent
            investigacion_intent['responses'] = [response]
            
            # Guardar los intents actualizados
            save_intents(intents)
            return True
        except Exception as e:
            print(f"Error actualizando intent de investigación: {e}")
            return False

class MemberManager:
    def __init__(self):
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.members_file = os.path.join(self.current_dir, "miembros_steam.json")
        
        if not os.path.exists(self.members_file):
            with open(self.members_file, 'w', encoding='utf-8') as file:
                json.dump({"miembros": []}, file, ensure_ascii=False, indent=4)
        
        self.members = self.load_members()

    def load_members(self):
        try:
            with open(self.members_file, 'r', encoding='utf-8') as file:
                data = json.load(file)
                if not isinstance(data, dict):
                    data = {"miembros": []}
                elif "miembros" not in data:
                    data["miembros"] = []
                return data["miembros"]
        except Exception as e:
            print(f"Error cargando miembros: {e}")
            return []

    def save_members(self, members):
        try:
            with open(self.members_file, 'w', encoding='utf-8') as file:
                json.dump({"miembros": members}, file, ensure_ascii=False, indent=4)
            return True
        except Exception as e:
            print(f"Error guardando miembros: {e}")
            return False

    def add_member(self, nombre, rol, descripcion, proyectos=None):
        try:
            # Verificar si ya existe un miembro con el mismo nombre
            for miembro in self.members:
                if miembro['nombre'].lower() == nombre.lower():
                    return False, "Este miembro ya existe"

            nuevo_miembro = {
                "nombre": nombre,
                "rol": rol,
                "descripcion": descripcion,
                "proyectos": proyectos or [],
                "fecha_ingreso": datetime.now().strftime("%Y-%m-%d")
            }
            
            self.members.append(nuevo_miembro)
            self.save_members(self.members)
            
            # Actualizar el intent de miembros
            self.update_miembros_intent()
            
            return True, "Miembro agregado correctamente"
        except Exception as e:
            return False, f"Error al agregar miembro: {str(e)}"

    def get_all_members(self):
        return self.members

    def get_member_by_name(self, nombre):
        """Obtiene un miembro por su nombre"""
        for miembro in self.members:
            if miembro['nombre'].lower() == nombre.lower():
                return miembro
        return None

    def get_member_info(self, nombre):
        """Obtiene la información detallada de un miembro"""
        miembro = self.get_member_by_name(nombre)
        if not miembro:
            return None
        
        # Asegurarse de que todos los campos existan
        miembro_info = {
            "nombre": miembro.get('nombre', ''),
            "rol": miembro.get('rol', ''),
            "descripcion": miembro.get('descripcion', ''),
            "proyectos": miembro.get('proyectos', []),
            "fecha_ingreso": miembro.get('fecha_ingreso', 'No especificada')
        }
        
        return miembro_info

    def edit_member(self, nombre_actual, nuevo_nombre=None, nuevo_rol=None, nueva_descripcion=None, nuevos_proyectos=None):
        """Edita los datos de un miembro existente"""
        try:
            miembro = self.get_member_by_name(nombre_actual)
            if not miembro:
                return False, "Miembro no encontrado"

            # Actualizar solo los campos proporcionados
            if nuevo_nombre:
                # Verificar si el nuevo nombre ya existe
                if nuevo_nombre.lower() != nombre_actual.lower():
                    if self.get_member_by_name(nuevo_nombre):
                        return False, "Ya existe un miembro con ese nombre"
                miembro['nombre'] = nuevo_nombre
            if nuevo_rol:
                miembro['rol'] = nuevo_rol
            if nueva_descripcion:
                miembro['descripcion'] = nueva_descripcion
            if nuevos_proyectos is not None:
                miembro['proyectos'] = nuevos_proyectos

            self.save_members(self.members)
            self.update_miembros_intent()
            return True, "Miembro actualizado correctamente"
        except Exception as e:
            return False, f"Error al editar miembro: {str(e)}"

    def delete_member(self, nombre):
        """Elimina un miembro del equipo"""
        try:
            miembro = self.get_member_by_name(nombre)
            if not miembro:
                return False, "Miembro no encontrado"

            self.members = [m for m in self.members if m['nombre'].lower() != nombre.lower()]
            self.save_members(self.members)
            self.update_miembros_intent()
            return True, "Miembro eliminado correctamente"
        except Exception as e:
            return False, f"Error al eliminar miembro: {str(e)}"

    def update_miembros_intent(self):
        try:
            # Cargar los intents actuales
            intents = load_intents()
            
            # Encontrar el intent de miembros
            miembros_intent = None
            for intent in intents['intents']:
                if intent.get('intent') == 'miembros_steam':
                    miembros_intent = intent
                    break
            
            if not miembros_intent:
                # Si no existe, crear uno nuevo
                miembros_intent = {
                    "intent": "miembros_steam",
                    "patterns": [
                        "quienes son los miembros",
                        "quienes trabajan en steam",
                        "quienes son parte del equipo",
                        "quienes conforman el equipo",
                        "quienes son los integrantes",
                        "quienes son los colaboradores",
                        "quienes son los participantes",
                        "quienes son los responsables",
                        "quienes son los encargados",
                        "quienes son los miembros del equipo",
                        "dime quienes son los miembros",
                        "muestrame los miembros",
                        "quiero conocer a los miembros",
                        "informacion de los miembros",
                        "datos de los miembros",
                        "lista de miembros",
                        "equipo de trabajo",
                        "personal de steam",
                        "quienes trabajan aqui",
                        "quienes son parte de steam",
                        "miembros",
                        "equipo",
                        "personal",
                        "colaboradores",
                        "integrantes",
                        "quienes son",
                        "quienes trabajan",
                        "quienes participan"
                    ],
                    "responses": []
                }
                intents['intents'].append(miembros_intent)
            
            # Crear la respuesta con los miembros actuales
            if self.members:
                response = "👥 EQUIPO STEAM\n"
                response += "════════════════════════════════════════\n\n"
                
                for miembro in self.members:
                    response += f"👤 {miembro.get('nombre', 'Sin nombre')}\n"
                    response += f"   🎯 {miembro.get('rol', 'Sin rol')}\n"
                    response += f"   📅 Ingreso: {miembro.get('fecha_ingreso', 'No especificada')}\n"
                    proyectos = miembro.get('proyectos', [])
                    if proyectos:
                        response += f"   📋 Proyectos: {', '.join(proyectos)}\n"
                    response += "   ────────────────────────────────\n"
                
                response += "\nPara ver información detallada de un miembro, usa: !miembroinfo|nombre"
            else:
                response = "Actualmente no hay miembros registrados en el equipo STEAM."
            
            # Actualizar la respuesta en el intent
            miembros_intent['responses'] = [response]
            
            # Guardar los intents actualizados
            save_intents(intents)
            return True
        except Exception as e:
            print(f"Error actualizando intent de miembros: {e}")
            return False

class WordMatrix:
    def __init__(self):
        self.matrix = defaultdict(lambda: defaultdict(int))
        self.word_to_index = {}
        self.index_to_word = {}
        self.next_index = 0
        self.intent_to_index = {}
        self.index_to_intent = {}
        self.next_intent_index = 0
        
    def add_word(self, word):
        if word not in self.word_to_index:
            self.word_to_index[word] = self.next_index
            self.index_to_word[self.next_index] = word
            self.next_index += 1
            
    def add_intent(self, intent):
        if intent not in self.intent_to_index:
            self.intent_to_index[intent] = self.next_intent_index
            self.index_to_intent[self.next_intent_index] = intent
            self.next_intent_index += 1
            
    def update_matrix(self, words, intent):
        self.add_intent(intent)
        intent_idx = self.intent_to_index[intent]
        
        for word in words:
            self.add_word(word)
            word_idx = self.word_to_index[word]
            self.matrix[word_idx][intent_idx] += 1
            
    def get_intent_scores(self, words):
        scores = defaultdict(float)
        for word in words:
            if word in self.word_to_index:
                word_idx = self.word_to_index[word]
                for intent_idx, count in self.matrix[word_idx].items():
                    intent = self.index_to_intent[intent_idx]
                    scores[intent] += count
        return scores
    
    def save(self, filename):
        data = {
            'matrix': dict(self.matrix),
            'word_to_index': dict(self.word_to_index),
            'index_to_word': dict(self.index_to_word),
            'intent_to_index': dict(self.intent_to_index),
            'index_to_intent': dict(self.index_to_intent),
            'next_index': self.next_index,
            'next_intent_index': self.next_intent_index
        }
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
            
    def load(self, filename):
        try:
            with open(filename, 'rb') as f:
                data = pickle.load(f)
            self.matrix = defaultdict(lambda: defaultdict(int), data['matrix'])
            self.word_to_index = data['word_to_index']
            self.index_to_word = data['index_to_word']
            self.intent_to_index = data['intent_to_index']
            self.index_to_intent = data['index_to_intent']
            self.next_index = data['next_index']
            self.next_intent_index = data['next_intent_index']
            return True
        except:
            return False

class IntentLearner:
    def __init__(self):
        try:
            self.vectorizer = TfidfVectorizer(
                tokenizer=obtener_palabras_clave,
                stop_words=list(stop_words),
                ngram_range=(1, 2)
            )
            self.word_matrix = WordMatrix()
            self.patterns = []
            self.intents = []
            self.tfidf_matrix = None
            self.is_trained = False
            self.min_confidence = 0.45
            self.learning_rate = 0.5
            self.pending_learning = {}  # Diccionario para almacenar interacciones pendientes
            self.load_learning_data()
        except Exception as e:
            print(f"Error inicializando IntentLearner: {e}")
            self.vectorizer = TfidfVectorizer(
                tokenizer=obtener_palabras_clave,
                stop_words=list(stop_words),
                ngram_range=(1, 2)
            )
            self.word_matrix = WordMatrix()
            self.patterns = []
            self.intents = []
            self.tfidf_matrix = None
            self.is_trained = False
            self.min_confidence = 0.45
            self.learning_rate = 0.5
            self.pending_learning = {}

    def load_learning_data(self):
        try:
            if os.path.exists('word_matrix.pkl'):
                if self.word_matrix.load('word_matrix.pkl'):
                    print("Datos de aprendizaje cargados correctamente")
                    return True
            print("No se encontraron datos de aprendizaje previos")
            return False
        except Exception as e:
            print(f"Error cargando datos de aprendizaje: {e}")
            return False
        
    def save_learning_data(self):
        try:
            self.word_matrix.save('word_matrix.pkl')
            print("Datos de aprendizaje guardados correctamente")
            return True
        except Exception as e:
            print(f"Error guardando datos de aprendizaje: {e}")
            return False

    def train(self, patterns, intents):
        try:
            if not patterns or not intents:
                print("Error: No hay patrones o intents para entrenar")
                return False
                
            self.patterns = patterns
            self.intents = intents
            
            # Imprimir información de debug
            print(f"Entrenando con {len(patterns)} patrones y {len(intents)} intents")
            print("Ejemplo de patrones:", patterns[:3])
            print("Ejemplo de intents:", intents[:3])
            
            # Entrenar el vectorizador
            self.tfidf_matrix = self.vectorizer.fit_transform(patterns)
            
            # Actualizar la matriz de palabras con más peso
            for pattern, intent in zip(patterns, intents):
                palabras = obtener_palabras_clave(pattern)
                # Actualizar múltiples veces para reforzar el aprendizaje
                for _ in range(3):
                    self.word_matrix.update_matrix(palabras, intent)
            
            self.is_trained = True
            self.save_learning_data()
            
            print("Entrenamiento completado exitosamente")
            return True
        except Exception as e:
            print(f"Error en el entrenamiento: {e}")
            self.is_trained = False
            return False
        
    def handle_unknown_input(self, text):
        """Maneja entradas no entendidas y solicita explicación"""
        if text in self.pending_learning:
            # Si ya estamos esperando una explicación para este texto
            explanation = text
            original_text = self.pending_learning[text]
            self.learn_from_explanation(original_text, explanation)
            return "¡Gracias por la explicación! He aprendido algo nuevo. 😊"
        else:
            # Si es una nueva entrada no entendida
            self.pending_learning[text] = text
            return "No entendí bien eso. ¿Podrías explicarme qué querías decir? 🤔"

    def learn_from_explanation(self, original_text, explanation):
        """Aprende de la explicación del usuario y crea un nuevo intent"""
        try:
            # Obtener palabras clave de la explicación
            palabras = obtener_palabras_clave(explanation)
            if not palabras:
                return False

            # Encontrar la palabra más recurrente que no sea stop word
            word_counts = {}
            for palabra in palabras:
                if palabra not in stop_words:
                    word_counts[palabra] = word_counts.get(palabra, 0) + 1

            if not word_counts:
                return False

            # Obtener la palabra más común
            most_common_word = max(word_counts.items(), key=lambda x: x[1])[0]
            
            # Crear un nuevo intent basado en la palabra más común
            new_intent = {
                "intent": f"nuevo_{most_common_word}",
                "patterns": [original_text],
                "responses": [explanation]
            }

            # Agregar el nuevo intent a los intents existentes
            if 'intents' not in intents:
                intents['intents'] = []
            
            intents['intents'].append(new_intent)
            
            # Guardar los intents actualizados
            save_intents(intents)
            
            # Reentrenar el modelo con el nuevo intent
            self.train([p for intent in intents['intents'] for p in intent['patterns']],
                      [intent['intent'] for intent in intents['intents'] for _ in intent['patterns']])
            
            print(f"Nuevo intent creado: {most_common_word}")
            return True
        except Exception as e:
            print(f"Error aprendiendo de la explicación: {e}")
            return False

    def predict_intent(self, text):
        if not self.is_trained:
            print("Error: El vectorizador no está entrenado")
            return {}
            
        try:
            # Verificar si es una explicación pendiente
            if text in self.pending_learning:
                return {'pending_explanation': 1.0}
            
            # Obtener palabras clave
            palabras = obtener_palabras_clave(text)
            if not palabras:
                print("No se encontraron palabras clave válidas")
                return {}
            
            # Calcular similitud TF-IDF
            text_tfidf = self.vectorizer.transform([text])
            similarities = cosine_similarity(text_tfidf, self.tfidf_matrix)
            
            # Obtener scores de la matriz de palabras
            word_matrix_scores = self.word_matrix.get_intent_scores(palabras)
            
            # Combinar scores con pesos ajustados
            combined_scores = {}
            for i, intent in enumerate(self.intents):
                tfidf_score = similarities[0][i]
                matrix_score = word_matrix_scores.get(intent, 0)
                combined_scores[intent] = (tfidf_score * 0.4) + (matrix_score * 0.6)
            
            # Verificar si hay algún score mayor que 0
            if not any(score > 0 for score in combined_scores.values()):
                print("No se encontraron similitudes significativas")
                # Asignar un pequeño score a los intents más probables basado en palabras clave
                for intent in self.intents:
                    if any(palabra in text.lower() for palabra in intent.lower().split('_')):
                        combined_scores[intent] = 0.1
                if not any(score > 0 for score in combined_scores.values()):
                    # Si aún no hay scores, asignar al intent más genérico
                    combined_scores['no_entendido'] = 0.1
            
            # Normalizar scores
            max_score = max(combined_scores.values()) if combined_scores else 0
            if max_score > 0:
                for intent in combined_scores:
                    combined_scores[intent] /= max_score
            
            print(f"Scores de predicción: {combined_scores}")
            return combined_scores
        except Exception as e:
            print(f"Error en predict_intent: {e}")
            return {}

    def learn_from_interaction(self, text, intent, success):
        if success:
            try:
                palabras = obtener_palabras_clave(text)
                # Actualizar la matriz con la nueva tasa de aprendizaje
                for _ in range(2):  # Mantenemos 2 iteraciones para un aprendizaje más estable
                    self.word_matrix.update_matrix(palabras, intent)
                self.save_learning_data()
                print(f"Aprendizaje registrado para intent: {intent} con tasa: {self.learning_rate} y confianza: {self.min_confidence}")
            except Exception as e:
                print(f"Error en learn_from_interaction: {e}")

# Funciones auxiliares
def limpiar_texto(texto):
    texto = texto.lower()
    texto = ''.join(c for c in unicodedata.normalize('NFD', texto)
                   if unicodedata.category(c) != 'Mn')
    texto = ''.join(c if c not in string.punctuation else ' ' for c in texto)
    return ' '.join(texto.split())

def lematizar_palabra(palabra):
    """Lematiza una palabra usando WordNet"""
    return lemmatizer.lemmatize(palabra.lower())

def obtener_palabras_clave(texto):
    """Obtiene palabras clave del texto con lematización"""
    texto = limpiar_texto(texto)
    palabras = texto.split()
    palabras_lematizadas = [lematizar_palabra(p) for p in palabras]
    return [p for p in palabras_lematizadas if p not in stop_words]

# Configuración de personalidad y contexto
class BotPersonality:
    def __init__(self):
        self.conversation_history = deque(maxlen=5)
        self.current_context = None
        self.last_intent = None
        self.emojis = {
            'saludo': '👋',
            'despedida': '👋',
            'pregunta': '❓',
            'exito': '✅',
            'error': '❌',
            'informacion': 'ℹ️',
            'feliz': '😊',
            'pensativo': '🤔',
            'corto': '💬',
            'curioso': '🤔',
            'enojado': '😠'
        }
        self.introducciones = {
            'afirmativo': [
                "¡Claro que sí! 😊",
                "Por supuesto, con gusto te ayudo. 😊",
                "¡Me encanta esa pregunta! 😊",
                "¡Excelente pregunta! 😊",
                "Con mucho gusto te respondo. 😊"
            ],
            'informativo': [
                "Te cuento que... ℹ️",
                "Déjame explicarte... ℹ️",
                "Según la información que tengo... ℹ️",
                "Te informo que... ℹ️"
            ],
            'pregunta': [
                "¿Sabías que...? 🤔",
                "Te pregunto... 🤔",
                "¿Te gustaría saber...? 🤔"
            ]
        }
        self.cierres = {
            'general': [
                "¿Te gustaría saber más sobre este tema?",
                "¿Puedo ayudarte con algo más?",
                "¿Hay algo más en lo que pueda ayudarte?",
                "¿Tienes alguna otra pregunta?"
            ],
            'especifico': {
                'evento': [
                    "¿Te gustaría saber más sobre algún evento en particular?",
                    "¿Quieres que te cuente más detalles sobre algún evento?"
                ],
                'steam': [
                    "¿Te interesa saber más sobre el aula STEAM?",
                    "¿Quieres conocer más sobre nuestras actividades STEAM?"
                ]
            }
        }
        self.transiciones = {
            'mismo_tema': [
                "Continuando con el tema...",
                "Siguiendo con lo que mencionabas...",
                "Retomando tu pregunta anterior..."
            ],
            'nuevo_tema': [
                "Cambiando de tema...",
                "Sobre otro asunto...",
                "En relación a tu nueva pregunta..."
            ]
        }

    def get_respuesta_corta(self, palabra):
        """Obtiene una respuesta apropiada para palabras cortas comunes"""
        palabra = palabra.lower().strip()
        return random.choice(RESPUESTAS_CORTAS.get(palabra, []))

    def get_respuesta_curiosa(self):
        """Obtiene una respuesta creativa para palabras fuera de contexto"""
        return random.choice(RESPUESTAS_CURIOSAS)

    def get_respuesta_no_entendido(self):
        """Obtiene una respuesta variada cuando no entiende"""
        return random.choice(RESPUESTAS_NO_ENTENDIDO)

    def get_introduccion(self, intent_type):
        """Obtiene una introducción aleatoria según el tipo de respuesta"""
        return random.choice(self.introducciones.get(intent_type, self.introducciones['afirmativo']))

    def get_cierre(self, intent=None):
        """Obtiene un cierre apropiado según el contexto"""
        if intent and intent in self.cierres['especifico']:
            return random.choice(self.cierres['especifico'][intent])
        return random.choice(self.cierres['general'])

    def get_transicion(self, last_intent, current_intent):
        """Obtiene una transición apropiada según el cambio de tema"""
        if last_intent == current_intent:
            return random.choice(self.transiciones['mismo_tema'])
        return random.choice(self.transiciones['nuevo_tema'])

    def construir_respuesta(self, base_response, intent, last_intent=None):
        """Construye una respuesta más natural y contextual"""
        # Determinar el tipo de introducción
        intent_type = 'afirmativo'
        if any(palabra in base_response.lower() for palabra in ['es', 'son', 'tiene', 'tienen']):
            intent_type = 'informativo'
        elif '?' in base_response:
            intent_type = 'pregunta'

        # Verificar si la respuesta base ya incluye una introducción
        ya_tiene_introduccion = any(
            intro.lower() in base_response.lower() 
            for intro_list in self.introducciones.values() 
            for intro in intro_list
        )

        # Construir la respuesta
        partes = []
        
        # Agregar transición solo si hay un last_intent y es diferente al actual
        if last_intent and last_intent != intent:
            partes.append(self.get_transicion(last_intent, intent))
        
        # Agregar introducción solo si no la tiene
        if not ya_tiene_introduccion:
            partes.append(self.get_introduccion(intent_type))
        
        # Agregar respuesta base
        partes.append(base_response)
        
        # Agregar cierre solo si:
        # 1. La respuesta no es muy larga
        # 2. No es un saludo o despedida
        # 3. No es un error
        if (len(base_response) < 100 and 
            intent not in ['saludo', 'despedida', 'error'] and
            not any(cierre.lower() in base_response.lower() 
                   for cierre_list in self.cierres['general'] 
                   for cierre in cierre_list)):
            partes.append(self.get_cierre(intent))
        
        # Unir todas las partes y limpiar espacios extra
        respuesta_final = " ".join(partes)
        respuesta_final = " ".join(respuesta_final.split())  # Limpiar espacios extra
        
        return respuesta_final

    def get_time_based_greeting(self):
        """Obtiene un saludo basado en la hora del día"""
        hora = datetime.now().hour
        if 5 <= hora < 12:
            return "¡Buenos días! 🌅"
        elif 12 <= hora < 19:
            return "¡Buenas tardes! ☀️"
        else:
            return "¡Buenas noches! 🌙"
    
    def add_to_history(self, user_message, bot_response, intent):
        """Agrega una interacción al historial de conversación"""
        self.conversation_history.append({
            'user': user_message,
            'bot': bot_response,
            'intent': intent,
            'timestamp': datetime.now()
        })
        self.last_intent = intent
    
    def get_context_aware_response(self, base_response, intent):
        """Personaliza la respuesta según el contexto y tipo de intent"""
        # Personalizar respuesta según el contexto
        if intent == 'saludo':
            return f"{self.get_time_based_greeting()} {base_response}"
        
        # Agregar emoji según el tipo de respuesta
        emoji = self.emojis.get(intent, '💬')
        
        # Manejar respuestas ofensivas
        if intent == 'ofensivo':
            return f"{base_response} {self.emojis['enojado']}"
        
        return f"{emoji} {base_response}"
    
    def learn_from_success(self, user_message, bot_response, intent):
        """Registra una interacción exitosa para aprendizaje"""
        self.add_to_history(user_message, bot_response, intent)
        return True

# Inicializar la personalidad del bot
bot_personality = BotPersonality()

# Modificar la función encontrar_mejor_respuesta
def encontrar_mejor_respuesta(pregunta, intents):
    """Encuentra la mejor respuesta usando múltiples métricas"""
    try:
        print(f"Procesando pregunta: {pregunta}")
        
        # Limpiar y preparar la pregunta
        pregunta_limpia = limpiar_texto(pregunta)
        palabras = pregunta_limpia.split()
        print(f"Pregunta limpia: {pregunta_limpia}")
        
        # Diccionario de intents con sus variaciones y contextos
        intents_avanzados = {
            'ubicacion_steam': {
                'palabras_clave': ['donde', 'ubicada', 'ubicacion', 'localizacion', 'direccion', 'lugar', 'sitio', 'local', 'espacio'],
                'variaciones': ['dónde está', 'en qué lugar', 'cuál es la dirección', 'dónde se encuentra', 'dónde queda'],
                'contextos': ['aula', 'steam', 'espacio', 'laboratorio', 'salón']
            },
            'horarios_steam': {
                'palabras_clave': ['horario', 'horarios', 'hora', 'cuando', 'abierto', 'cerrado', 'abre', 'cierra', 'tiempo'],
                'variaciones': ['a qué hora', 'en qué horario', 'cuándo está abierto', 'cuándo cierra', 'cuándo abre'],
                'contextos': ['aula', 'steam', 'acceso', 'entrada', 'salida']
            },
            'recursos_steam': {
                'palabras_clave': ['recursos', 'equipos', 'herramientas', 'materiales', 'tecnologia', 'dispositivos', 'instrumentos', 'aparatos'],
                'variaciones': ['qué tienen', 'qué equipos', 'qué herramientas', 'qué tecnología', 'qué dispositivos'],
                'contextos': ['aula', 'steam', 'laboratorio', 'espacio', 'salón']
            },
            'proyectos_steam': {
                'palabras_clave': ['proyectos', 'proyecto', 'investigacion', 'investigaciones', 'estudios', 'trabajos', 'iniciativas'],
                'variaciones': ['qué proyectos', 'qué investigaciones', 'qué estudios', 'qué trabajos', 'qué iniciativas'],
                'contextos': ['aula', 'steam', 'investigación', 'desarrollo', 'innovación']
            },
            'eventos_steam': {
                'palabras_clave': ['eventos', 'evento', 'actividades', 'talleres', 'cursos', 'charlas', 'seminarios', 'conferencias'],
                'variaciones': ['qué eventos', 'qué actividades', 'qué talleres', 'qué cursos', 'qué charlas'],
                'contextos': ['aula', 'steam', 'programación', 'calendario', 'agenda']
            },
            'miembros_steam': {
                'palabras_clave': ['miembros', 'equipo', 'personas', 'quienes', 'integrantes', 'participantes', 'colaboradores', 'personal'],
                'variaciones': ['quiénes son', 'quién está', 'quién forma parte', 'quién trabaja', 'quién participa'],
                'contextos': ['aula', 'steam', 'equipo', 'personal', 'staff']
            },
            'requisitos_steam': {
                'palabras_clave': ['requisitos', 'necesito', 'necesita', 'requiere', 'como participar', 'como unirse', 'condiciones', 'requerimientos'],
                'variaciones': ['qué necesito', 'qué se necesita', 'cómo puedo', 'cómo debo', 'qué debo tener'],
                'contextos': ['participar', 'unirse', 'acceso', 'ingreso', 'inscripción']
            },
            'normas_steam': {
                'palabras_clave': ['normas', 'reglas', 'protocolos', 'procedimientos', 'como funciona', 'pautas', 'directrices', 'lineamientos'],
                'variaciones': ['cómo funciona', 'qué normas', 'qué reglas', 'qué protocolos', 'qué procedimientos'],
                'contextos': ['aula', 'steam', 'funcionamiento', 'operación', 'uso']
            },
            'contacto_steam': {
                'palabras_clave': ['contacto', 'contactar', 'comunicar', 'email', 'correo', 'telefono', 'numero', 'información', 'datos'],
                'variaciones': ['cómo contactar', 'dónde contactar', 'cómo comunicarse', 'dónde escribir', 'dónde llamar'],
                'contextos': ['comunicación', 'información', 'contacto', 'datos', 'coordinación']
            },
            'aula_steam': {
                'palabras_clave': ['que es', 'que significa', 'que quiere decir', 'explicame', 'definicion', 'concepto', 'significado'],
                'variaciones': ['qué es', 'qué significa', 'qué quiere decir', 'cómo se define', 'cómo se explica'],
                'contextos': ['steam', 'aula', 'espacio', 'laboratorio', 'salón']
            }
        }
        
        # Función para calcular similitud entre textos
        def calcular_similitud(texto1, texto2):
            texto1 = texto1.lower()
            texto2 = texto2.lower()
            return SequenceMatcher(None, texto1, texto2).ratio()
        
        # Función para detectar contexto
        def detectar_contexto(pregunta, contextos):
            for contexto in contextos:
                if contexto in pregunta.lower():
                    return True
            return False
        
        # Función para detectar variaciones
        def detectar_variacion(pregunta, variaciones):
            for variacion in variaciones:
                if variacion in pregunta.lower():
                    return True
            return False
        
        # Detectar palabras ofensivas
        palabras_ofensivas = ["tonto", "idiota", "estupido", "imbecil", "cabron", "pendejo", "puto", "maricon", "hijo de puta", "subnormal", "mierda"]
        if any(palabra in pregunta_limpia for palabra in palabras_ofensivas):
            print("Detectada palabra ofensiva")
            respuestas_ofensivas = [
                "Por favor, mantengamos un lenguaje respetuoso. Estoy aquí para ayudarte con información sobre el aula STEAM.",
                "Prefiero mantener una conversación respetuosa. ¿En qué puedo ayudarte sobre el aula STEAM?",
                "Entiendo que puedas estar frustrado, pero prefiero mantener un diálogo respetuoso. ¿Cómo puedo ayudarte con el aula STEAM?"
            ]
            respuesta_base = random.choice(respuestas_ofensivas)
            bot_personality.add_to_history(pregunta, respuesta_base, 'ofensivo')
            return bot_personality.get_context_aware_response(respuesta_base, 'ofensivo')
        
        # Detectar si es una despedida
        palabras_despedida = ["adios", "hasta luego", "chao", "bye", "nos vemos"]
        if any(palabra in pregunta_limpia for palabra in palabras_despedida):
            print("Detectada despedida")
            for intent in intents['intents']:
                if intent['intent'] == 'despedida':
                    respuesta_base = random.choice(intent['responses'])
                    bot_personality.add_to_history(pregunta, respuesta_base, 'despedida')
                    return bot_personality.get_context_aware_response(respuesta_base, 'despedida')
        
        # Detectar si es un saludo
        palabras_saludo = ["hola", "buenos dias", "buenas tardes", "buenas noches", "hi", "hello"]
        if any(palabra in pregunta_limpia for palabra in palabras_saludo):
            print("Detectado saludo")
            for intent in intents['intents']:
                if intent['intent'] == 'saludo':
                    respuesta_base = random.choice(intent['responses'])
                    bot_personality.add_to_history(pregunta, respuesta_base, 'saludo')
                    return bot_personality.get_context_aware_response(respuesta_base, 'saludo')
        
        # Detectar si es una pregunta sobre el estado del bot
        palabras_estado = ["como estas", "como estas", "que tal", "que tal estas", "como te sientes", "como te encuentras", "todo bien", "estas bien", "como va todo"]
        if any(palabra in pregunta_limpia for palabra in palabras_estado):
            print("Detectada pregunta sobre estado del bot")
            for intent in intents['intents']:
                if intent['intent'] == 'estado_bot':
                    respuesta_base = random.choice(intent['responses'])
                    bot_personality.add_to_history(pregunta, respuesta_base, 'estado')
                    return bot_personality.get_context_aware_response(respuesta_base, 'estado')
        
        # Verificar el contexto de la conversación
        ultimo_intent = bot_personality.last_intent if hasattr(bot_personality, 'last_intent') else None
        print(f"Último intent: {ultimo_intent}")
        
        # Si el último intent fue sobre miembros, manejar preguntas de seguimiento
        if ultimo_intent == 'miembros_steam' and any(palabra in pregunta_limpia for palabra in ['mas', 'completa', 'detallada', 'informacion']):
            print("Detectada pregunta de seguimiento sobre miembros")
            # Obtener información detallada de los miembros
            miembros = member_manager.get_all_members()
            if miembros:
                response = "👥 INFORMACIÓN DETALLADA DE MIEMBROS\n"
                response += "════════════════════════════════════════\n\n"
                for miembro in miembros:
                    response += f"👤 {miembro.get('nombre', 'Sin nombre')}\n"
                    response += f"   🎯 Rol: {miembro.get('rol', 'Sin rol')}\n"
                    response += f"   📝 Descripción: {miembro.get('descripcion', 'Sin descripción')}\n"
                    response += f"   📅 Ingreso: {miembro.get('fecha_ingreso', 'No especificada')}\n"
                    proyectos = miembro.get('proyectos', [])
                    if proyectos:
                        response += f"   📋 Proyectos: {', '.join(proyectos)}\n"
                    response += "   ────────────────────────────────\n"
                bot_personality.add_to_history(pregunta, response, 'miembros_steam')
                return bot_personality.get_context_aware_response(response, 'miembros_steam')
        
        # Buscar coincidencia por intents avanzados
        print("Buscando coincidencia por intents avanzados...")
        mejor_intent = None
        mejor_puntaje = 0
        
        for intent_tag, config in intents_avanzados.items():
            puntaje = 0
            
            # Verificar palabras clave
            for palabra in config['palabras_clave']:
                if palabra in pregunta_limpia:
                    puntaje += 1
            
            # Verificar variaciones
            if detectar_variacion(pregunta, config['variaciones']):
                puntaje += 2
            
            # Verificar contexto
            if detectar_contexto(pregunta, config['contextos']):
                puntaje += 1.5
            
            # Verificar similitud con patrones existentes
            for intent in intents['intents']:
                if intent['intent'] == intent_tag:
                    for pattern in intent['patterns']:
                        similitud = calcular_similitud(pregunta, pattern)
                        if similitud > 0.7:  # Umbral de similitud
                            puntaje += similitud * 2
            
            if puntaje > mejor_puntaje:
                mejor_puntaje = puntaje
                mejor_intent = intent_tag
        
        if mejor_intent and mejor_puntaje > 1:
            print(f"Mejor intent encontrado: {mejor_intent} con puntaje: {mejor_puntaje}")
            for intent in intents['intents']:
                if intent['intent'] == mejor_intent:
                    respuesta_base = random.choice(intent['responses'])
                    bot_personality.add_to_history(pregunta, respuesta_base, mejor_intent)
                    return bot_personality.get_context_aware_response(respuesta_base, mejor_intent)
        
        # Si no se encuentra coincidencia, usar el sistema de aprendizaje
        print("No se encontró coincidencia, usando sistema de aprendizaje...")
        scores = intent_learner.predict_intent(pregunta)
        if scores:
            print(f"Scores de predicción: {scores}")
            mejor_intent = max(scores.items(), key=lambda x: x[1])[0]
            print(f"Mejor intent encontrado: {mejor_intent}")
            
            for intent in intents['intents']:
                if intent['intent'] == mejor_intent:
                    respuesta_base = random.choice(intent['responses'])
                    bot_personality.add_to_history(pregunta, respuesta_base, mejor_intent)
                    return bot_personality.get_context_aware_response(respuesta_base, mejor_intent)
        
        # Si todo lo anterior falla, usar una respuesta genérica
        print("Usando respuesta genérica...")
        respuestas_genericas = [
            "¿Te gustaría saber más sobre el aula STEAM? 😊",
            "¿En qué puedo ayudarte específicamente? 🤔",
            "¿Qué te gustaría conocer sobre nuestras actividades? 😊"
        ]
        respuesta_base = random.choice(respuestas_genericas)
        bot_personality.add_to_history(pregunta, respuesta_base, 'general')
        return bot_personality.get_context_aware_response(respuesta_base, 'general')
        
    except Exception as e:
        print(f"Error en encontrar_mejor_respuesta: {e}")
        # Respuestas por defecto en caso de error
        respuestas_error = [
            "Lo siento, hubo un error al procesar tu mensaje.",
            "Disculpa, algo salió mal. ¿Podrías intentarlo de nuevo?",
            "Ups, parece que hubo un problema. ¿Te importaría repetir tu mensaje?",
            "Lo siento, no pude procesar tu mensaje correctamente."
        ]
        try:
            respuesta_base = random.choice(respuestas_error)
        except:
            respuesta_base = "Lo siento, hubo un error al procesar tu mensaje."
        bot_personality.add_to_history(pregunta, respuesta_base, 'error')
        return bot_personality.get_context_aware_response(respuesta_base, 'error')

def get_events_info(query):
    """Obtener información sobre eventos basado en la consulta del usuario"""
    eventos = event_manager.get_upcoming_events()
    
    if not eventos:
        return "No hay eventos próximos programados."

    if "próximo" in query.lower() or "siguiente" in query.lower():
        evento = eventos[0]
        return format_event_response(evento)
    
    if "todos" in query.lower() or "lista" in query.lower():
        response = "Próximos eventos:\n\n"
        for evento in eventos:
            response += format_event_response(evento) + "\n---\n"
        return response
    
    # Por defecto, mostrar todos los eventos
    return get_all_events_summary()

def format_event_response(evento):
    """Formatear la respuesta de un evento"""
    fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
    return f"📅 {evento['nombre']}\n" \
           f"📆 Fecha: {fecha.strftime('%d/%m/%Y')}\n" \
           f"⏰ Hora: {fecha.strftime('%H:%M')}\n" \
           f"📍 Lugar: {evento['lugar']}\n" \
           f"ℹ️ {evento['descripcion']}"

def get_all_events_summary():
    """Obtener resumen de todos los eventos"""
    eventos = event_manager.get_upcoming_events()
    if not eventos:
        return "No hay eventos próximos programados."
    
    response = "📋 Resumen de próximos eventos:\n\n"
    for evento in eventos:
        fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
        response += f"• {evento['nombre']} - {fecha.strftime('%d/%m/%Y %H:%M')}\n"
    return response

def save_intents(intents_data):
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        intents_file = os.path.join(current_dir, "intents.json")
        with open(intents_file, 'w', encoding='utf-8') as file:
            json.dump(intents_data, file, ensure_ascii=False, indent=4)
        return True
    except Exception as e:
        print(f"Error guardando intents: {e}")
        return False

def load_intents():
    """Carga los intents desde el archivo JSON"""
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        intents_file = os.path.join(current_dir, "intents.json")
        
        print(f"Intentando cargar intents desde: {intents_file}")
        
        # Verificar si el archivo existe
        if not os.path.exists(intents_file):
            print("Archivo de intents no encontrado, creando uno nuevo")
            default_intents = {
                "intents": [
                    {
                        "intent": "saludo",
                        "patterns": ["hola", "buenos días", "buenas tardes", "buenas noches"],
                        "responses": ["¡Hola! ¿En qué puedo ayudarte?", "¡Hola! ¿Qué te gustaría saber sobre el aula STEAM?"]
                    },
                    {
                        "intent": "steam",
                        "patterns": ["qué es steam", "qué significa steam", "qué es el aula steam"],
                        "responses": ["STEAM es un enfoque educativo que integra Ciencia, Tecnología, Ingeniería, Arte y Matemáticas para fomentar el aprendizaje interdisciplinario."]
                    }
                ]
            }
            with open(intents_file, 'w', encoding='utf-8') as file:
                json.dump(default_intents, file, ensure_ascii=False, indent=4)
            print("Archivo de intents creado con intents por defecto")
            return default_intents
        
        # Cargar y validar el archivo
        print("Leyendo archivo de intents...")
        with open(intents_file, encoding="utf-8") as file:
            data = json.load(file)
            
        # Validar estructura básica
        if not isinstance(data, dict):
            print("Error: El archivo de intents no es un objeto JSON válido")
            return {"intents": []}
            
        if "intents" not in data:
            print("Error: No se encontró la clave 'intents' en el archivo")
            return {"intents": []}
            
        # Validar cada intent
        valid_intents = []
        print(f"Procesando {len(data['intents'])} intents...")
        for intent in data["intents"]:
            if not isinstance(intent, dict):
                print(f"Intent inválido (no es un diccionario): {intent}")
                continue
            if "intent" not in intent or "patterns" not in intent or "responses" not in intent:
                print(f"Intent inválido (faltan campos requeridos): {intent}")
                continue
            if not isinstance(intent["patterns"], list) or not isinstance(intent["responses"], list):
                print(f"Intent inválido (patterns o responses no son listas): {intent}")
                continue
            if not intent["patterns"] or not intent["responses"]:
                print(f"Intent inválido (patterns o responses vacíos): {intent}")
                continue
            print(f"Intent válido encontrado: {intent['intent']} con {len(intent['patterns'])} patrones y {len(intent['responses'])} respuestas")
            valid_intents.append(intent)
        
        # Si no hay intents válidos, crear uno por defecto
        if not valid_intents:
            print("No se encontraron intents válidos, creando uno por defecto")
            valid_intents = [{
                "intent": "saludo",
                "patterns": ["hola", "buenos días", "buenas tardes", "buenas noches"],
                "responses": ["¡Hola! ¿En qué puedo ayudarte?"]
            }]
        
        print(f"Total de intents válidos cargados: {len(valid_intents)}")
        return {"intents": valid_intents}
        
    except json.JSONDecodeError:
        print("Error: El archivo de intents no es un JSON válido")
        return {"intents": []}
    except Exception as e:
        print(f"Error al cargar intents: {e}")
        return {"intents": []}

def verificar_directorio_datos():
    """Verifica y prepara el directorio para los datos de aprendizaje"""
    try:
        # Verificar si el directorio actual tiene permisos de escritura
        test_file = 'test_write.tmp'
        with open(test_file, 'w') as f:
            f.write('test')
        os.remove(test_file)
        
        # Crear archivo de datos inicial si no existe
        if not os.path.exists('word_matrix.pkl'):
            word_matrix = WordMatrix()
            word_matrix.save('word_matrix.pkl')
            
        return True
    except Exception as e:
        print(f"Error verificando directorio de datos: {e}")
        return False

def inicializar_sistema_aprendizaje():
    try:
        patterns = []
        intent_tags = []
        
        print("Iniciando inicialización del sistema de aprendizaje...")
        
        # Asegurarse de que intents está cargado
        global intents
        if not intents or 'intents' not in intents:
            intents = load_intents()
            if not intents or 'intents' not in intents:
                print("Error: No se pudieron cargar los intents")
                return False
        
        print(f"Número de intents disponibles: {len(intents['intents'])}")
        
        # Verificar que hay al menos un intent básico
        if not intents['intents']:
            print("No hay intents disponibles, creando uno básico...")
            intents['intents'] = [{
                "intent": "saludo",
                "patterns": ["hola", "buenos días", "buenas tardes", "buenas noches"],
                "responses": ["¡Hola! ¿En qué puedo ayudarte?", "¡Hola! ¿Qué te gustaría saber sobre el aula STEAM?"]
            }]
            save_intents(intents)
        
        # Preparar datos para entrenamiento
        for intent in intents['intents']:
            if not isinstance(intent, dict):
                continue
                
            tag = intent.get('intent')
            if not tag:
                print(f"Intent sin tag encontrado: {intent}")
                continue
                
            current_patterns = intent.get('patterns', [])
            if not current_patterns:
                print(f"Intent {tag} sin patrones")
                continue
                
            print(f"Procesando intent {tag} con {len(current_patterns)} patrones")
            for pattern in current_patterns:
                patterns.append(pattern)
                intent_tags.append(tag)
        
        print(f"Total de patrones recolectados: {len(patterns)}")
        print(f"Total de tags recolectados: {len(intent_tags)}")
        
        if patterns and intent_tags:
            print("Iniciando entrenamiento...")
            if intent_learner.train(patterns, intent_tags):
                print("Sistema de aprendizaje inicializado correctamente")
                return True
            else:
                print("Error al entrenar el sistema de aprendizaje")
                return False
        else:
            print("No hay suficientes datos para entrenar el sistema")
            return False
    except Exception as e:
        print(f"Error al inicializar el sistema de aprendizaje: {e}")
        return False

# Inicializar componentes
event_manager = EventManager()
project_manager = ProjectManager()
member_manager = MemberManager()
verificar_directorio_datos()

# Hacer intents global
global intents
intents = load_intents()

# Inicializar el sistema de aprendizaje
intent_learner = IntentLearner()
if not inicializar_sistema_aprendizaje():
    print("Error: No se pudo inicializar el sistema de aprendizaje")
    # Asegurarse de que al menos hay un intent básico
    if not intents or 'intents' not in intents or not intents['intents']:
        intents = {
            "intents": [
                {
                    "intent": "saludo",
                    "patterns": ["hola", "buenos días", "buenas tardes", "buenas noches"],
                    "responses": ["¡Hola! ¿En qué puedo ayudarte?", "¡Hola! ¿Qué te gustaría saber sobre el aula STEAM?"]
                }
            ]
        }
        save_intents(intents)

# Rutas y funciones principales
@app.route('/')
def home():
    # Verificar si existe el logo
    logo_path = os.path.join(app.static_folder, 'img', 'logo.png')
    logo_exists = os.path.exists(logo_path)
    return render_template('index.html', logo_exists=logo_exists)

@app.route('/send_message', methods=['POST'])
def send_message():
    global intents  # Hacer intents accesible globalmente
    global is_admin_mode  # Hacer is_admin_mode accesible globalmente
    try:
        data = request.json
        if not data:
            return jsonify({"error": "Datos no válidos"}), 400
            
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({"error": "Mensaje vacío"}), 400
        
        # Procesar comandos especiales
        if message.startswith('!'):
            if message.lower() == '!ayuda':
                help_text = """
📋 COMANDOS DISPONIBLES:

Para Usuarios:
• !eventos - Ver todos los eventos programados
• !eventospasados - Ver eventos pasados
• !eventosmes|MM|YYYY - Ver eventos de un mes específico
• !eventodia|YYYY-MM-DD - Ver eventos de un día específico
• !proyectos - Ver todos los proyectos activos
• !proyectosestado|estado - Ver proyectos por estado
• !proyectosmiembro|nombre - Ver proyectos de un miembro
• !miembros - Ver todos los miembros del equipo
• !miembroinfo|nombre - Ver información detallada de un miembro específico
• !ayuda - Mostrar esta ayuda

Para Administradores:
• !login - Iniciar sesión como administrador
• !logout - Cerrar sesión de administrador

Gestión de Eventos:
• !evento|nombre|YYYY-MM-DD|HH:MM|lugar|descripción - Agregar nuevo evento
• !editarevento|nombre_actual|nuevo_nombre|nueva_fecha|nueva_hora|nuevo_lugar|nueva_descripción - Editar evento
• !eliminarevento|nombre - Eliminar evento
• !asistente|nombre_evento|nombre_asistente - Agregar asistente a evento
• !removerasistente|nombre_evento|nombre_asistente - Remover asistente de evento
• !documentoevento|nombre_evento|nombre_documento|url - Agregar documento a evento

Gestión de Proyectos:
• !proyecto|nombre|descripción|encargado - Agregar nuevo proyecto
• !editarproyecto|nombre_actual|nuevo_nombre|nueva_descripción|nuevo_encargado|nuevo_estado - Editar proyecto
• !eliminarproyecto|nombre - Eliminar proyecto
• !miembroproyecto|nombre_proyecto|nombre_miembro - Agregar miembro a proyecto
• !removermiembroproyecto|nombre_proyecto|nombre_miembro - Remover miembro de proyecto
• !documentoproyecto|nombre_proyecto|nombre_documento|url - Agregar documento a proyecto

Gestión de Miembros:
• !miembro|nombre|rol|descripción|proyectos - Agregar nuevo miembro
• !editarmiembro|nombre_actual|nuevo_nombre|nuevo_rol|nueva_descripción|nuevos_proyectos - Editar miembro
• !eliminarmiembro|nombre - Eliminar miembro

Estadísticas:
• !estadisticas - Ver estadísticas generales
• !estadisticaseventos - Ver estadísticas de eventos
• !estadisticasproyectos - Ver estadísticas de proyectos

Ejemplos:
1. Agregar evento:
!evento|Taller de Impresión 3D|2024-04-20|14:30|Aula STEAM|Taller introductorio a la impresión 3D

2. Agregar proyecto:
!proyecto|Análisis de Datos|Estudio de patrones de aprendizaje|Juan Pérez

3. Agregar miembro:
!miembro|Juan Pérez|Investigador|Especialista en análisis de datos|Proyecto1,Proyecto2

4. Editar miembro:
!editarmiembro|Juan Pérez|Juan Carlos Pérez|Investigador Senior|Experto en análisis de datos|Proyecto1,Proyecto2,Proyecto3

5. Eliminar miembro:
!eliminarmiembro|Juan Pérez

6. Ver información de un miembro:
!miembroinfo|Juan Pérez
"""
                return jsonify({"response": help_text})
            
            if message.lower() == '!eventos':
                eventos = event_manager.get_upcoming_events()
                if not eventos:
                    return jsonify({"response": "No hay eventos programados próximamente."})
                
                response = "📅 EVENTOS PROGRAMADOS:\n\n"
                for evento in eventos:
                    fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                    response += f"📌 {evento['nombre']}\n"
                    response += f"📆 Fecha: {fecha.strftime('%d/%m/%Y')}\n"
                    response += f"⏰ Hora: {fecha.strftime('%H:%M')}\n"
                    response += f"📍 Lugar: {evento['lugar']}\n"
                    response += f"ℹ️ {evento['descripcion']}\n"
                    if evento['asistentes']:
                        response += f"👥 Asistentes: {', '.join(evento['asistentes'])}\n"
                    response += "─────────────────────\n"
                return jsonify({"response": response})

            if message.lower() == '!eventospasados':
                eventos = event_manager.get_past_events()
                if not eventos:
                    return jsonify({"response": "No hay eventos pasados registrados."})
                
                response = "📅 EVENTOS PASADOS:\n\n"
                for evento in eventos:
                    fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                    response += f"📌 {evento['nombre']}\n"
                    response += f"📆 Fecha: {fecha.strftime('%d/%m/%Y')}\n"
                    response += f"⏰ Hora: {fecha.strftime('%H:%M')}\n"
                    response += f"📍 Lugar: {evento['lugar']}\n"
                    response += f"ℹ️ {evento['descripcion']}\n"
                    if evento['asistentes']:
                        response += f"👥 Asistentes: {', '.join(evento['asistentes'])}\n"
                    response += "─────────────────────\n"
                return jsonify({"response": response})

            if message.startswith('!eventosmes'):
                try:
                    parts = message.split('|')
                    if len(parts) != 3:
                        return jsonify({"response": "Formato incorrecto. Uso: !eventosmes|MM|YYYY\nEjemplo: !eventosmes|04|2024"})
                    
                    _, mes, año = [p.strip() for p in parts]
                    eventos = event_manager.get_events_by_month(int(mes), int(año))
                    
                    if not eventos:
                        return jsonify({"response": f"No hay eventos programados para {mes}/{año}."})
                    
                    response = f"📅 EVENTOS DE {mes}/{año}:\n\n"
                    for evento in eventos:
                        fecha = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                        response += f"📌 {evento['nombre']}\n"
                        response += f"📆 Fecha: {fecha.strftime('%d/%m/%Y')}\n"
                        response += f"⏰ Hora: {fecha.strftime('%H:%M')}\n"
                        response += f"📍 Lugar: {evento['lugar']}\n"
                        response += f"ℹ️ {evento['descripcion']}\n"
                        if evento['asistentes']:
                            response += f"👥 Asistentes: {', '.join(evento['asistentes'])}\n"
                        response += "─────────────────────\n"
                    return jsonify({"response": response})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!eventodia'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !eventodia|YYYY-MM-DD\nEjemplo: !eventodia|2024-04-20"})
                    
                    _, fecha = [p.strip() for p in parts]
                    eventos = event_manager.get_events_by_date(fecha)
                    
                    if not eventos:
                        return jsonify({"response": f"No hay eventos programados para {fecha}."})
                    
                    response = f"📅 EVENTOS DEL {fecha}:\n\n"
                    for evento in eventos:
                        fecha_hora = datetime.strptime(evento['fecha'], "%Y-%m-%d %H:%M")
                        response += f"📌 {evento['nombre']}\n"
                        response += f"⏰ Hora: {fecha_hora.strftime('%H:%M')}\n"
                        response += f"📍 Lugar: {evento['lugar']}\n"
                        response += f"ℹ️ {evento['descripcion']}\n"
                        if evento['asistentes']:
                            response += f"👥 Asistentes: {', '.join(evento['asistentes'])}\n"
                        response += "─────────────────────\n"
                    return jsonify({"response": response})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.lower() == '!proyectos':
                proyectos = project_manager.projects
                if not proyectos:
                    return jsonify({"response": "No hay proyectos activos en este momento."})
                
                response = "📋 PROYECTOS:\n\n"
                for proyecto in proyectos:
                    response += f"📌 {proyecto['nombre']}\n"
                    response += f"👤 Encargado: {proyecto['encargado']}\n"
                    response += f"📝 Descripción: {proyecto['descripcion']}\n"
                    response += f"📅 Inicio: {proyecto['fecha_inicio']}\n"
                    response += f"📊 Estado: {proyecto['estado']}\n"
                    if proyecto['miembros']:
                        response += f"👥 Miembros: {', '.join(proyecto['miembros'])}\n"
                    response += "─────────────────────\n"
                return jsonify({"response": response})

            if message.startswith('!proyectosestado'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !proyectosestado|estado\nEjemplo: !proyectosestado|En desarrollo"})
                    
                    _, estado = [p.strip() for p in parts]
                    proyectos = project_manager.get_projects_by_state(estado)
                    
                    if not proyectos:
                        return jsonify({"response": f"No hay proyectos en estado '{estado}'."})
                    
                    response = f"📋 PROYECTOS EN ESTADO '{estado}':\n\n"
                    for proyecto in proyectos:
                        response += f"📌 {proyecto['nombre']}\n"
                        response += f"👤 Encargado: {proyecto['encargado']}\n"
                        response += f"📝 Descripción: {proyecto['descripcion']}\n"
                        response += f"📅 Inicio: {proyecto['fecha_inicio']}\n"
                        if proyecto['miembros']:
                            response += f"👥 Miembros: {', '.join(proyecto['miembros'])}\n"
                        response += "─────────────────────\n"
                    return jsonify({"response": response})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!proyectosmiembro'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !proyectosmiembro|nombre\nEjemplo: !proyectosmiembro|Juan Pérez"})
                    
                    _, nombre = [p.strip() for p in parts]
                    proyectos = project_manager.get_projects_by_member(nombre)
                    
                    if not proyectos:
                        return jsonify({"response": f"No se encontraron proyectos para el miembro '{nombre}'."})
                    
                    response = f"📋 PROYECTOS DE {nombre}:\n\n"
                    for proyecto in proyectos:
                        response += f"📌 {proyecto['nombre']}\n"
                        response += f"👤 Encargado: {proyecto['encargado']}\n"
                        response += f"📝 Descripción: {proyecto['descripcion']}\n"
                        response += f"📅 Inicio: {proyecto['fecha_inicio']}\n"
                        response += f"📊 Estado: {proyecto['estado']}\n"
                        response += "─────────────────────\n"
                    return jsonify({"response": response})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.lower() == '!estadisticas':
                stats_eventos = event_manager.get_event_statistics()
                stats_proyectos = project_manager.get_project_statistics()
                
                response = "📊 ESTADÍSTICAS GENERALES\n"
                response += "════════════════════════════════════════\n\n"
                
                if stats_eventos:
                    response += "📅 EVENTOS:\n"
                    response += f"• Total de eventos: {stats_eventos['total_eventos']}\n"
                    response += "• Eventos por estado:\n"
                    for estado, cantidad in stats_eventos['eventos_por_estado'].items():
                        response += f"  - {estado}: {cantidad}\n"
                    response += "\n"
                
                if stats_proyectos:
                    response += "📋 PROYECTOS:\n"
                    response += f"• Total de proyectos: {stats_proyectos['total_proyectos']}\n"
                    response += "• Proyectos por estado:\n"
                    for estado, cantidad in stats_proyectos['proyectos_por_estado'].items():
                        response += f"  - {estado}: {cantidad}\n"
                
                return jsonify({"response": response})

            # Verificar si es un comando de administrador
            if not is_admin_mode:
                return jsonify({"response": "Necesitas iniciar sesión como administrador. Usa !login"})

            # Comandos de administración de eventos
            if message.startswith('!editarevento'):
                try:
                    parts = message.split('|')
                    if len(parts) != 7:
                        return jsonify({"response": "Formato incorrecto. Uso: !editarevento|nombre_actual|nuevo_nombre|nueva_fecha|nueva_hora|nuevo_lugar|nueva_descripción"})
                    
                    _, nombre_actual, nuevo_nombre, nueva_fecha, nueva_hora, nuevo_lugar, nueva_descripcion = [p.strip() for p in parts]
                    success, msg = event_manager.edit_event(nombre_actual, nuevo_nombre, nueva_fecha, nueva_hora, nuevo_lugar, nueva_descripcion)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!eliminarevento'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !eliminarevento|nombre"})
                    
                    _, nombre = [p.strip() for p in parts]
                    success, msg = event_manager.delete_event(nombre)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!asistente'):
                try:
                    parts = message.split('|')
                    if len(parts) != 3:
                        return jsonify({"response": "Formato incorrecto. Uso: !asistente|nombre_evento|nombre_asistente"})
                    
                    _, nombre_evento, nombre_asistente = [p.strip() for p in parts]
                    success, msg = event_manager.add_attendee(nombre_evento, nombre_asistente)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!removerasistente'):
                try:
                    parts = message.split('|')
                    if len(parts) != 3:
                        return jsonify({"response": "Formato incorrecto. Uso: !removerasistente|nombre_evento|nombre_asistente"})
                    
                    _, nombre_evento, nombre_asistente = [p.strip() for p in parts]
                    success, msg = event_manager.remove_attendee(nombre_evento, nombre_asistente)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!documentoevento'):
                try:
                    parts = message.split('|')
                    if len(parts) != 4:
                        return jsonify({"response": "Formato incorrecto. Uso: !documentoevento|nombre_evento|nombre_documento|url"})
                    
                    _, nombre_evento, nombre_documento, url = [p.strip() for p in parts]
                    success, msg = event_manager.add_document_to_event(nombre_evento, nombre_documento, url)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            # Comandos de administración de proyectos
            if message.startswith('!editarproyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 6:
                        return jsonify({"response": "Formato incorrecto. Uso: !editarproyecto|nombre_actual|nuevo_nombre|nueva_descripción|nuevo_encargado|nuevo_estado"})
                    
                    _, nombre_actual, nuevo_nombre, nueva_descripcion, nuevo_encargado, nuevo_estado = [p.strip() for p in parts]
                    success, msg = project_manager.edit_project(nombre_actual, nuevo_nombre, nueva_descripcion, nuevo_encargado, nuevo_estado)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!eliminarproyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !eliminarproyecto|nombre"})
                    
                    _, nombre = [p.strip() for p in parts]
                    success, msg = project_manager.delete_project(nombre)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!miembroproyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 3:
                        return jsonify({"response": "Formato incorrecto. Uso: !miembroproyecto|nombre_proyecto|nombre_miembro"})
                    
                    _, nombre_proyecto, nombre_miembro = [p.strip() for p in parts]
                    success, msg = project_manager.add_member_to_project(nombre_proyecto, nombre_miembro)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!removermiembroproyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 3:
                        return jsonify({"response": "Formato incorrecto. Uso: !removermiembroproyecto|nombre_proyecto|nombre_miembro"})
                    
                    _, nombre_proyecto, nombre_miembro = [p.strip() for p in parts]
                    success, msg = project_manager.remove_member_from_project(nombre_proyecto, nombre_miembro)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            if message.startswith('!documentoproyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 4:
                        return jsonify({"response": "Formato incorrecto. Uso: !documentoproyecto|nombre_proyecto|nombre_documento|url"})
                    
                    _, nombre_proyecto, nombre_documento, url = [p.strip() for p in parts]
                    success, msg = project_manager.add_document_to_project(nombre_proyecto, nombre_documento, url)
                    return jsonify({"response": msg})
                except Exception as e:
                    return jsonify({"response": f"Error: {str(e)}"})

            # Comandos existentes...
            if message.lower() == '!login':
                return jsonify({
                    "response": "Por favor, ingresa tus credenciales de administrador",
                    "require_login": True
                })

            if message.lower() == '!logout':
                if is_admin_mode:
                    is_admin_mode = False
                    return jsonify({"response": "Has cerrado sesión como administrador."})
                else:
                    return jsonify({"response": "No has iniciado sesión como administrador."})

            if message.startswith('!evento'):
                try:
                    parts = message.split('|')
                    if len(parts) != 6:
                        return jsonify({"response": "Formato incorrecto. Uso: !evento|nombre|YYYY-MM-DD|HH:MM|lugar|descripción"})
                    
                    _, nombre, fecha, hora, lugar, descripcion = parts
                    success, msg = event_manager.add_event(
                        nombre.strip(),
                        fecha.strip(),
                        hora.strip(),
                        lugar.strip(),
                        descripcion.strip()
                    )
                    if success:
                        return jsonify({"response": f"Evento agregado correctamente:\n📅 {nombre}\n📆 Fecha: {fecha}\n⏰ Hora: {hora}\n📍 Lugar: {lugar}"})
                    else:
                        return jsonify({"response": f"Error: {msg}"})
                except Exception as e:
                    return jsonify({"response": f"Error al agregar evento: {str(e)}"})

            if message.startswith('!proyecto'):
                try:
                    parts = message.split('|')
                    if len(parts) != 4:
                        return jsonify({"response": "Formato incorrecto. Uso: !proyecto|nombre|descripción|encargado"})
                    
                    _, nombre, descripcion, encargado = [p.strip() for p in parts]
                    success, msg = project_manager.add_project(nombre, descripcion, encargado)
                    if success:
                        return jsonify({
                            "response": f"✅ Proyecto agregado correctamente:\n" + 
                                       f"📋 Nombre: {nombre}\n" +
                                       f"👤 Encargado: {encargado}\n" +
                                       f"📝 Descripción: {descripcion}"
                        })
                    else:
                        return jsonify({"response": f"❌ Error: {msg}"})
                except Exception as e:
                    return jsonify({"response": f"❌ Error al procesar el proyecto: {str(e)}"})

            if message.startswith('!miembro'):
                try:
                    parts = message.split('|')
                    if len(parts) != 5:
                        return jsonify({"response": "Formato incorrecto. Uso: !miembro|nombre|rol|descripción|proyectos"})
                    
                    _, nombre, rol, descripcion, proyectos_str = [p.strip() for p in parts]
                    proyectos = [p.strip() for p in proyectos_str.split(',')] if proyectos_str else []
                    success, msg = member_manager.add_member(nombre, rol, descripcion, proyectos)
                    if success:
                        return jsonify({
                            "response": f"✅ Miembro agregado correctamente:\n" + 
                                       f"👤 Nombre: {nombre}\n" +
                                       f"🎯 Rol: {rol}\n" +
                                       f"📝 Descripción: {descripcion}\n" +
                                       (f"📋 Proyectos: {', '.join(proyectos)}\n" if proyectos else "")
                        })
                    else:
                        return jsonify({"response": f"❌ Error: {msg}"})
                except Exception as e:
                    return jsonify({"response": f"❌ Error al procesar el miembro: {str(e)}"})

            if message.startswith('!editarmiembro'):
                try:
                    parts = message.split('|')
                    if len(parts) != 6:
                        return jsonify({"response": "Formato incorrecto. Uso: !editarmiembro|nombre_actual|nuevo_nombre|nuevo_rol|nueva_descripción|nuevos_proyectos"})
                    
                    _, nombre_actual, nuevo_nombre, nuevo_rol, nueva_descripcion, nuevos_proyectos_str = [p.strip() for p in parts]
                    nuevos_proyectos = [p.strip() for p in nuevos_proyectos_str.split(',')] if nuevos_proyectos_str else None
                    success, msg = member_manager.edit_member(nombre_actual, nuevo_nombre, nuevo_rol, nueva_descripcion, nuevos_proyectos)
                    if success:
                        return jsonify({
                            "response": f"✅ Miembro actualizado correctamente:\n" + 
                                       (f"👤 Nombre: {nuevo_nombre}\n" if nuevo_nombre else "") +
                                       (f"🎯 Rol: {nuevo_rol}\n" if nuevo_rol else "") +
                                       (f"📝 Descripción: {nueva_descripcion}\n" if nueva_descripcion else "") +
                                       (f"📋 Proyectos: {', '.join(nuevos_proyectos)}\n" if nuevos_proyectos else "")
                        })
                    else:
                        return jsonify({"response": f"❌ Error: {msg}"})
                except Exception as e:
                    return jsonify({"response": f"❌ Error al procesar la edición del miembro: {str(e)}"})

            if message.startswith('!eliminarmiembro'):
                try:
                    parts = message.split('|')
                    if len(parts) != 2:
                        return jsonify({"response": "Formato incorrecto. Uso: !eliminarmiembro|nombre"})
                    
                    _, nombre = [p.strip() for p in parts]
                    success, msg = member_manager.delete_member(nombre)
                    if success:
                        return jsonify({"response": f"✅ Miembro '{nombre}' eliminado correctamente"})
                    else:
                        return jsonify({"response": f"❌ Error: {msg}"})
                except Exception as e:
                    return jsonify({"response": f"❌ Error al procesar la eliminación del miembro: {str(e)}"})

        # Procesar preguntas normales
        try:
            if not intents or 'intents' not in intents:
                intents = load_intents()
            
            if not intent_learner.is_trained:
                print("Sistema no entrenado, intentando reentrenar...")
                if not inicializar_sistema_aprendizaje():
                    respuesta_base = bot_personality.get_respuesta_no_entendido()
                    return jsonify({"response": bot_personality.get_context_aware_response(respuesta_base, 'error')})
            
            response = encontrar_mejor_respuesta(message, intents)
            return jsonify({"response": response})
        except Exception as e:
            print(f"Error al procesar mensaje: {e}")
            respuesta_base = bot_personality.get_respuesta_no_entendido()
            return jsonify({"response": bot_personality.get_context_aware_response(respuesta_base, 'error')})
            
    except Exception as e:
        print(f"Error general en send_message: {e}")
        return jsonify({"error": "Error interno del servidor"}), 500

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username', '')
    password = data.get('password', '')
    
    global is_admin_mode
    if username in admin_credentials and admin_credentials[username] == password:
        is_admin_mode = True
        return jsonify({"response": "✅ Modo administrador activado. Usa !ayuda para ver los comandos disponibles."})
    else:
        return jsonify({"response": "❌ Credenciales incorrectas"}), 401

@app.route('/api/events', methods=['GET'])
def get_events():
    eventos = event_manager.get_upcoming_events()
    return jsonify({'events': eventos})

@app.route('/evaluate_response', methods=['POST'])
def evaluate_response():
    data = request.json
    pregunta = data.get('question', '')
    respuesta = data.get('response', '')
    es_correcta = data.get('is_correct', False)
    
    if not pregunta or not respuesta:
        return jsonify({"error": "Se requieren pregunta y respuesta"}), 400
    
    # Obtener el intent correspondiente a la respuesta
    intent_tag = None
    for intent in intents['intents']:
        if respuesta in intent['responses']:
            intent_tag = intent['intent']
            break
    
    if intent_tag:
        # Aprender de la interacción
        intent_learner.learn_from_interaction(pregunta, intent_tag, es_correcta)
        return jsonify({"message": "Evaluación registrada y aprendizaje actualizado"})
    else:
        return jsonify({"error": "No se encontró el intent correspondiente"}), 400

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False) 