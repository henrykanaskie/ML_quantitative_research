import numpy as np

class Kalman_Filter():
  def __init__(self, x, P, F, H, Q, R):
    self.x = x #stores current price and trend [price, trend]
    self.P = P #uncertainty covariance
    self.F = F #prediction matrix (physics)
    self.H = H #measurement matrix
    self.Q = Q #process noise (the trust in the physics)
    self.R = R #measurement noise (the trust in the data)

  
  def predict(self):
    # TODO: project state forward using constant velocity model
    self.x = self.F @ self.x
    self.P = self.F @ self.P @ self.F.T + self.Q


  def update(self, measured_price):
    # TODO: calculates kalman gain and corrects prediction
    # innovation (error)
    # compare real price to predicted price
    z = np.array([[measured_price]])
    error = z - self.H @ self.x

    # innovation covariance
    s = self.H @ self.P @ self.H.T + self.R

    # kalman gain
    # This decides the weight: closer to 1 trusts the data, closer to 0 trusts the math.
    k = self.P @ self.H.T @ np.linalg.inv(s)

    self.x = self.x + (k @ error)
    identity = np.eye(self.P.shape[0])
    self.P = (identity - (k @ self.H)) @ self.P

  def get_state(self):
    # TODO: get denoised price for FFT/ML model
    return float(self.x[0, 0])
  


if __name__ == "__main__":
  F = np.array([[1,1], [0,1]])
  H = np.array([[1,0]])
  Q = np.array([[0.001, 0], [0, 0.001]])
  x = np.array([[100], [0]])
  P = np.array([[1,0], [0,1]])
  R = np.array([1.0])

  kalman = Kalman_Filter(x, P, F, H, Q, R)

  test_measurements = [103.2, 107.1, 104.8, 106.0, 105.5]
  for price in test_measurements:
    kalman.predict()
    kalman.update(price)
    denoised = kalman.get_state()
    print(f"Measured: {price:.2f} | Filtered: {denoised:.2f}")
    