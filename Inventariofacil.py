print("Inventario STEAM ")
# Inventario para aula STEAM por nombre de componente, referencia, cantidad

# Diccionario para almacenar el inventario
inventario = {}

print("Inventario STEAM")

while True:
    print("\nOpciones:")
    print("1. Agregar componente")
    print("2. Eliminar componente")
    print("3. Mostrar inventario")
    print("4. Salir")

    opcion = input("Selecciona una opción (1-4): ")

    if opcion == "1":
        nombre = input("Nombre del componente: ")
        referencia = input("Referencia del componente: ")
        cantidad = int(input("Cantidad: "))

        # Agregar al inventario
        inventario[nombre] = {"referencia": referencia, "cantidad": cantidad}
        print(f"Componente '{nombre}' agregado al inventario.")
        with open("inventario.txt", "a") as f:
            f.write(f"{nombre},{referencia},{cantidad}\n")
            


    elif opcion == "2":
        nombre = input("Nombre del componente a eliminar: ")
        if nombre in inventario:
            del inventario[nombre]
            print(f"Componente '{nombre}' eliminado del inventario.")
        else:
            print(f"El componente '{nombre}' no existe en el inventario.")

    elif opcion == "3":
        if not inventario:
            print("El inventario está vacío.")
        else:
            print("\nInventario actual:")
            for nombre, datos in inventario.items():
                print(f"- {nombre}: Referencia: {datos['referencia']}, Cantidad: {datos['cantidad']}")

    elif opcion == "4":
        print("Saliendo del programa...")
        break

    else:
        print("Opción no válida. Intenta de nuevo.")
