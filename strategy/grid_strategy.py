from dataclasses import dataclass


@dataclass
class GridSettings:
    """Store the configuration for our grid."""
    grid_spacing_pips: float = 10.0
    number_of_levels: int = 3


def calculate_grid_levels(
    center_price: float,
    settings: GridSettings,
) -> list[float]:
    """Calculate grid prices above and below a reference price."""

    if center_price <= 0:
        raise ValueError("Center price must be greater than zero.")

    if settings.grid_spacing_pips <= 0:
        raise ValueError("Grid spacing must be greater than zero.")

    if settings.number_of_levels < 1:
        raise ValueError("Number of levels must be at least one.")

    # For conventional EUR/USD pricing, one pip is 0.0001.
    pip_size = 0.0001
    spacing = settings.grid_spacing_pips * pip_size

    # Generate levels below and above the reference price.
    levels = [
        round(center_price + (i * spacing), 5)
        for i in range(-settings.number_of_levels,
                       settings.number_of_levels + 1)
    ]

    return levels


def find_nearest_grid_level(
    current_price: float,
    grid_levels: list[float],
) -> float:
    """Return the grid level closest to the current price."""

    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    if not grid_levels:
        raise ValueError("Grid levels cannot be empty.")

    return min(grid_levels, key=lambda level: abs(level - current_price))