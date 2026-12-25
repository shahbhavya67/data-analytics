
import numpy as np


class DataAnalytics:
    """A NumPy-based toolkit for array and statistical operations."""

    def __init__(self, array=None):
        self.__array = None

        if array is not None:
            self.__array = np.asarray(array)

    # ---------------- CLASS AND STATIC METHODS ----------------

    @classmethod
    def from_array(cls, array):
        """Create a DataAnalytics object from an existing array."""
        return cls(array)

    @staticmethod
    def is_valid_array(array):
        """Check whether the input can be converted into a NumPy array."""
        try:
            np.asarray(array, dtype=float)
            return True
        except (ValueError, TypeError):
            return False

    # ---------------- PRIVATE METHODS ----------------

    def __check_array(self):
        """Ensure that an array has been created."""
        if self.__array is None:
            raise ValueError("Please create an array first.")

    def __display_array(self, title, array):
        print(f"\n{title}:")
        print(array)

    # ---------------- ARRAY MANAGEMENT ----------------

    def create_array(self, dimensions, shape=None):
        """Create a 1D, 2D, or 3D NumPy array."""

        if dimensions == 1:
            count = int(input("Enter the number of elements: "))
            if count <= 0:
                raise ValueError("Number of elements must be positive.")

            values = list(map(float, input(
                f"Enter {count} elements separated by spaces: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            self.__array = np.array(values)

        elif dimensions == 2:
            rows = int(input("Enter number of rows: "))
            columns = int(input("Enter number of columns: "))

            if rows <= 0 or columns <= 0:
                raise ValueError("Rows and columns must be positive.")

            count = rows * columns
            values = list(map(float, input(
                f"Enter {count} elements separated by spaces: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            self.__array = np.array(values).reshape(rows, columns)

        elif dimensions == 3:
            layers = int(input("Enter number of layers: "))
            rows = int(input("Enter number of rows: "))
            columns = int(input("Enter number of columns: "))

            if min(layers, rows, columns) <= 0:
                raise ValueError("All dimensions must be positive.")

            count = layers * rows * columns
            values = list(map(float, input(
                f"Enter {count} elements separated by spaces: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            self.__array = np.array(values).reshape(
                layers, rows, columns
            )

        else:
            raise ValueError("Choose 1, 2, or 3 dimensions.")

        self.__display_array("Array created successfully", self.__array)

    def show_array(self):
        self.__check_array()
        self.__display_array("Current Array", self.__array)

    # ---------------- INDEXING AND SLICING ----------------

    def indexing_slicing(self):
        self.__check_array()

        print("\nCurrent Array:")
        print(self.__array)
        print("\nEnter an index or slice for each dimension.")
        print("Examples: 0 | 0,1 | 0:2,1:3 | :,1")

        expression = input("Enter index/slice: ").strip()
        parts = [part.strip() for part in expression.split(",")]

        if len(parts) != self.__array.ndim:
            print(f"Please enter exactly {self.__array.ndim} "
                  "index/slice value(s).")
            return

        selectors = []

        for part in parts:
            if ":" in part:
                values = part.split(":")
                if len(values) not in (2, 3):
                    raise ValueError("Invalid slice format.")

                values += [""] * (3 - len(values))
                selectors.append(
                    slice(
                        int(values[0]) if values[0] else None,
                        int(values[1]) if values[1] else None,
                        int(values[2]) if values[2] else None
                    )
                )
            else:
                selectors.append(int(part))

        result = self.__array[tuple(selectors)]
        self.__display_array("Selected Result", result)

    # ---------------- MATHEMATICAL OPERATIONS ----------------

    def mathematical_operations(self):
        self.__check_array()

        print("\nMathematical Operations")
        print("1. Addition")
        print("2. Subtraction")
        print("3. Multiplication (element-wise)")
        print("4. Division")
        print("5. Dot Product")
        print("6. Matrix Multiplication")

        choice = input("Enter your choice: ").strip()

        if choice in ("1", "2", "3", "4"):
            values = list(map(float, input(
                f"Enter {self.__array.size} elements for the "
                "second array: "
            ).split()))

            if len(values) != self.__array.size:
                raise ValueError(
                    f"Please enter exactly {self.__array.size} values."
                )

            second_array = np.array(values).reshape(self.__array.shape)

            if choice == "1":
                result = np.add(self.__array, second_array)
                operation = "Addition"

            elif choice == "2":
                result = np.subtract(self.__array, second_array)
                operation = "Subtraction"

            elif choice == "3":
                result = np.multiply(self.__array, second_array)
                operation = "Element-wise Multiplication"

            else:
                if np.any(second_array == 0):
                    raise ZeroDivisionError(
                        "Division by zero is not allowed."
                    )
                result = np.divide(self.__array, second_array)
                operation = "Division"

        elif choice in ("5", "6"):
            if self.__array.ndim != 2:
                raise ValueError(
                    "Dot product and matrix multiplication "
                    "require a 2D array."
                )

            rows = int(input("Enter rows of the second matrix: "))
            columns = int(input("Enter columns of the second matrix: "))

            if rows <= 0 or columns <= 0:
                raise ValueError("Matrix dimensions must be positive.")

            count = rows * columns
            values = list(map(float, input(
                f"Enter {count} elements: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            second_array = np.array(values).reshape(rows, columns)

            if choice == "5":
                result = np.dot(self.__array, second_array)
                operation = "Dot Product"
            else:
                result = np.matmul(self.__array, second_array)
                operation = "Matrix Multiplication"

        else:
            print("Invalid choice.")
            return

        self.__display_array("Original Array", self.__array)
        self.__display_array("Second Array", second_array)
        self.__display_array(f"Result of {operation}", result)

    # ---------------- COMBINE AND SPLIT ----------------

    def combine_split(self):
        self.__check_array()

        print("\n1. Combine Arrays")
        print("2. Split Array")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            axis = int(input(
                "Enter axis (0 for vertical, 1 for horizontal): "
            ))

            if axis < 0 or axis >= self.__array.ndim:
                raise ValueError("Invalid axis.")

            shape = list(self.__array.shape)
            count = int(np.prod(shape))

            values = list(map(float, input(
                f"Enter {count} elements for the second array: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            second_array = np.array(values).reshape(self.__array.shape)

            result = np.concatenate(
                (self.__array, second_array), axis=axis
            )

            self.__display_array("Original Array", self.__array)
            self.__display_array("Second Array", second_array)
            self.__display_array("Combined Array", result)

        elif choice == "2":
            axis = int(input(
                f"Enter split axis (0 to {self.__array.ndim - 1}): "
            ))

            if axis < 0 or axis >= self.__array.ndim:
                raise ValueError("Invalid axis.")

            sections = int(input("Enter number of sections: "))

            if sections <= 0:
                raise ValueError("Sections must be positive.")

            result = np.array_split(self.__array, sections, axis=axis)

            print("\nSplit Arrays:")
            for index, part in enumerate(result, start=1):
                print(f"\nPart {index}:")
                print(part)

        else:
            print("Invalid choice.")

    # ---------------- SEARCH, SORT AND FILTER ----------------

    def search_sort_filter(self):
        self.__check_array()

        print("\n1. Search for a value")
        print("2. Sort the array")
        print("3. Filter values")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            value = float(input("Enter value to search: "))
            positions = np.argwhere(self.__array == value)

            if positions.size:
                print(f"Value {value} found at index/indices:")
                print(positions.tolist())
            else:
                print("Value not found.")

        elif choice == "2":
            order = input(
                "Enter A for ascending or D for descending: "
            ).strip().upper()

            if order not in ("A", "D"):
                print("Invalid sorting order.")
                return

            if self.__array.ndim == 1:
                result = np.sort(self.__array)
            else:
                axis = int(input(
                    f"Enter sorting axis (0 to {self.__array.ndim - 1}): "
                ))

                if axis < 0 or axis >= self.__array.ndim:
                    raise ValueError("Invalid axis.")

                result = np.sort(self.__array, axis=axis)

            if order == "D":
                result = np.flip(result)

            self.__display_array("Sorted Array", result)

        elif choice == "3":
            print("\n1. Greater than")
            print("2. Less than")
            print("3. Equal to")
            print("4. Greater than or equal to")
            print("5. Less than or equal to")

            condition = input("Choose condition: ").strip()
            value = float(input("Enter comparison value: "))

            conditions = {
                "1": self.__array > value,
                "2": self.__array < value,
                "3": self.__array == value,
                "4": self.__array >= value,
                "5": self.__array <= value
            }

            if condition not in conditions:
                print("Invalid condition.")
                return

            result = self.__array[conditions[condition]]
            self.__display_array("Filtered Values", result)

        else:
            print("Invalid choice.")

    # ---------------- AGGREGATION AND STATISTICS ----------------

    def compute_statistics(self):
        self.__check_array()

        print("\nStatistical Operations")
        print("1. Sum")
        print("2. Mean")
        print("3. Median")
        print("4. Standard Deviation")
        print("5. Variance")
        print("6. Minimum and Maximum")
        print("7. Percentiles")
        print("8. Correlation Coefficient")

        choice = input("Enter your choice: ").strip()
        array = self.__array

        operations = {
            "1": ("Sum", np.sum),
            "2": ("Mean", np.mean),
            "3": ("Median", np.median),
            "4": ("Standard Deviation", np.std),
            "5": ("Variance", np.var),
            "6": ("Minimum", np.min)
        }

        if choice in operations:
            name, function = operations[choice]
            print(f"\n{name}: {function(array)}")

            if choice == "6":
                print(f"Maximum: {np.max(array)}")

        elif choice == "7":
            percentile = float(input(
                "Enter percentile (0 to 100): "
            ))

            if not 0 <= percentile <= 100:
                raise ValueError("Percentile must be between 0 and 100.")

            result = np.percentile(array, percentile)
            print(f"\n{percentile}th Percentile: {result}")

        elif choice == "8":
            count = array.size
            values = list(map(float, input(
                f"Enter {count} values for the second array: "
            ).split()))

            if len(values) != count:
                raise ValueError(f"Please enter exactly {count} values.")

            second_array = np.array(values).reshape(array.shape)

            if np.std(array) == 0 or np.std(second_array) == 0:
                raise ValueError(
                    "Correlation is undefined for constant arrays."
                )

            result = np.corrcoef(
                array.flatten(), second_array.flatten()
            )[0, 1]

            print(f"\nCorrelation Coefficient: {result:.4f}")

        else:
            print("Invalid choice.")
