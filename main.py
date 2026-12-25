
import numpy as np
import importlib.util
from pathlib import Path


def _load_data_analytics():
    module_path = Path(__file__).resolve().parent / "data_analytics.py"

    if not module_path.is_file():
        raise ImportError(
            f"Could not find 'data_analytics.py' at {module_path}"
        )

    spec = importlib.util.spec_from_file_location("data_analytics", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load 'data_analytics.py' from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "DataAnalytics"):
        raise ImportError("The module 'data_analytics' does not define 'DataAnalytics'")

    return module.DataAnalytics


DataAnalytics = _load_data_analytics()


def display_menu():
    print("\n" + "=" * 45)
    print("          WELCOME TO NUMPY ANALYZER")
    print("=" * 45)
    print("1. Create a NumPy Array")
    print("2. Indexing and Slicing")
    print("3. Mathematical Operations")
    print("4. Combine or Split Arrays")
    print("5. Search, Sort, or Filter Arrays")
    print("6. Compute Aggregates and Statistics")
    print("7. Display Current Array")
    print("8. Exit")
    print("=" * 45)


def main():
    analyzer = DataAnalytics()

    print("\nWelcome to the NumPy Analyzer!")

    while True:
        display_menu()

        try:
            choice = input("Enter your choice: ").strip()

            if choice == "1":
                print("\nChoose Array Type:")
                print("1. 1D Array")
                print("2. 2D Array")
                print("3. 3D Array")

                dimensions = int(input("Enter your choice: "))

                if dimensions not in (1, 2, 3):
                    print("Please select 1, 2, or 3.")
                    continue

                analyzer.create_array(dimensions)

            elif choice == "2":
                analyzer.indexing_slicing()

            elif choice == "3":
                analyzer.mathematical_operations()

            elif choice == "4":
                analyzer.combine_split()

            elif choice == "5":
                analyzer.search_sort_filter()

            elif choice == "6":
                analyzer.compute_statistics()

            elif choice == "7":
                analyzer.show_array()

            elif choice == "8":
                print("\nThank you for using NumPy Analyzer!")
                print("Goodbye!")
                break

            else:
                print("Invalid choice. Please select 1 to 8.")

        except ValueError as error:
            print(f"\nInput Error: {error}")

        except ZeroDivisionError as error:
            print(f"\nCalculation Error: {error}")

        except IndexError:
            print("\nError: The selected index is out of range.")

        except Exception as error:
            print(f"\nUnexpected Error: {error}")


if __name__ == "__main__":
    main()
    
