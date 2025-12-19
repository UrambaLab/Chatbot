# Chatbot STEAM

Chatbot interactivo para el aula STEAM que proporciona información sobre proyectos, eventos, miembros y recursos.

## Requisitos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

## Instalación

1. Clonar el repositorio:
```bash
git clone [URL_DEL_REPOSITORIO]
cd Chatbot-STEAM-final2
```

2. Crear un entorno virtual (opcional pero recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Descargar recursos de NLTK:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

## Uso

1. Iniciar el servidor:
```bash
python app2.py
```

2. Abrir el navegador y acceder a:
```
http://localhost:5000
```

## Estructura del Proyecto

```
Chatbot-STEAM-final2/
├── app2.py                 # Aplicación principal
├── intents.json            # Intenciones y respuestas
├── miembros_steam.json     # Base de datos de miembros
├── proyectos_steam.json    # Base de datos de proyectos
├── eventos_steam.json      # Base de datos de eventos
├── requirements.txt        # Dependencias
├── README.md              # Documentación
├── templates2/            # Plantillas HTML
│   ├── index.html
│   └── chat.html
└── static2/               # Archivos estáticos
    ├── css/
    │   └── style.css
    ├── js/
    │   └── script.js
    └── img/
```

## Funcionalidades

- Información sobre el aula STEAM
- Gestión de proyectos
- Gestión de eventos
- Información de miembros
- Recursos disponibles
- Horarios y ubicación
- Requisitos y normas

## Comandos Especiales

- `!ayuda` - Mostrar lista de comandos disponibles
- `!eventos` - Ver eventos programados
- `!proyectos` - Ver proyectos activos
- `!miembros` - Ver lista de miembros
- `!login` - Acceder como administrador
- `!logout` - Cerrar sesión de administrador

## Contribución

1. Fork el repositorio
2. Crear una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abrir un Pull Request

## Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo LICENSE para detalles. 